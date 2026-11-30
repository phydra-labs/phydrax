#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Calderón BEM arbitrary-geometry bridge for Global Relation completion.

Assembles the exact interior Calderón boundary integral identity

    (1/2 M + K) gamma_0 u - V gamma_1 u + W_newton q[u; d] = 0

(and, optionally in 3D, the conforming hypersingular / adjoint double-layer row
``W gamma_0 u + (K' - 1/2 M^T) gamma_1 u + W_newton^(1) q[u; d] = 0``) on:

- simple closed 2D polygons (including non-convex domains such as L-shapes)
  using Phydrax's native ``ScalarLaplaceGalerkin2D``,
- multiply-connected 2D polygonal domains (counter-clockwise outer boundary
  with clockwise inner holes) reusing straight-panel closed-form and Duffy /
  adaptive Gauss--Kronrod quadrature from ``_galerkin_quadrature2d``, and
- watertight 3D surface triangle meshes wrapping Phydrax's native
  ``ClosedScalarCalderon3D`` / ``ScalarCalderonGalerkin3D`` for both Laplace
  (``sigma = 0``) and modified Helmholtz (``sigma = kappa^2 > 0``).

Partitioning boundary DOFs into prescribed, lift-encoded unknown, and auxiliary
unknown groups produces the exact finite Global Relation consumed directly by
``PreparedGlobalRelation.from_assembled_operators``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax.ein as ein

from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._numerics import gauss_kronrod_data
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ...._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
    real_number_array,
)
from ....enforcement import (
    CompletionRule,
    PreparedGlobalRelation,
    RhsEvaluator,
)
from ....enforcement._global_relation import _positional_arity
from ....geometry import MeshRegion
from ....geometry._affine_trace_lift import AbstractAffineTraceLift
from ....geometry._polygon import signed_area2
from ....linalg import AbstractLinearOperator, MaterializationPolicy, materialize
from ....typing import (
    as_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    parse,
    Scalar,
    Scope,
)
from ._galerkin3d import LaplaceSingleLayerDP0GalerkinPolicy3D
from ._galerkin_quadrature2d import (
    near_pair_values,
    PanelGeometry2D,
    regular_pair_values,
    regular_panel_rule,
    segment_distances,
    segment_layer_moments,
    sweep_workspace_bytes,
)
from ._galerkin_quadrature3d import _regular_rule
from ._scalar_calderon3d import ScalarKernelFamily3D
from ._scalar_conforming3d import (
    ClosedScalarCalderon3D,
    prepare_scalar_calderon_3d,
    ScalarCalderonGalerkin3D,
)
from ._scalar_galerkin2d import (
    ClosedPolygonalCurve2D,
    prepare_scalar_laplace_galerkin_2d,
    ScalarLaplaceGalerkin2D,
    ScalarLaplaceGalerkinPolicy2D,
)


# ---------------------------------------------------------------------------
# Closed Selectors & Nominal Dimensions
# ---------------------------------------------------------------------------


type CalderonGeometryKind = Literal["polygon-2d", "multi-polygon-2d", "surface-mesh-3d"]
type CalderonKernelFamily = Literal["laplace", "modified-helmholtz"]


class _VolumePointDim(Dim, minimum=1):
    """Number of interior volume quadrature points."""


class _CoordDim(Dim, minimum=2):
    """Ambient Euclidean spatial dimension (2 or 3)."""


_EPSILON = float(np.finfo(np.float64).eps)
_NEWTON_2D_CHUNK = 256
_NEWTON_3D_CHUNK = 64
_NEWTON_3D_NEAR_RATIO = 1.0
_NEWTON_3D_MAX_DEPTH = 8
_NEWTON_3D_MAX_ACTIVE = 250_000
_NEWTON_3D_NEAR_TOL = 1e-6
_CALDERON_GATE_TOLERANCE = 1e-10
_KRONROD_ORDER_2D = 21
_MATERIALIZE_COL_CHUNK = 64


# ---------------------------------------------------------------------------
# Small Validation & Geometry Helpers
# ---------------------------------------------------------------------------


def _host_finite_float64(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = real_number_array(value, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite entries.")
    return arr


def _dense_policy(rows: int, cols: int, /) -> MaterializationPolicy:
    entries = max(1, rows * cols)
    nbytes = entries * np.dtype(np.float64).itemsize
    return MaterializationPolicy(
        max_entries=max(entries, 1024),
        max_bytes=max(nbytes * 2, 64 * 1024),
        max_workspace_bytes=max(nbytes * 4, 256 * 1024),
    )


def _validate_dof_group(
    indices: Sequence[int],
    total: int,
    name: str,
    /,
) -> tuple[int, ...]:
    if isinstance(indices, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of integer DOF indices.")
    parsed: list[int] = []
    seen: set[int] = set()
    for raw in indices:
        idx = nonnegative_integer(raw, f"{name} entry")
        if idx >= total:
            raise ValueError(
                f"{name} index {idx} is out of range for total DOF count {total}."
            )
        if idx in seen:
            raise ValueError(f"{name} contains duplicate DOF index {idx}.")
        seen.add(idx)
        parsed.append(idx)
    return tuple(sorted(parsed))


def _validate_dof_partition(
    total: int,
    prescribed: Sequence[int],
    encoded: Sequence[int],
    auxiliary: Sequence[int],
    trace_name: str,
    /,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    pre = _validate_dof_group(prescribed, total, f"prescribed_{trace_name}")
    enc = _validate_dof_group(encoded, total, f"unknown_encoded_{trace_name}")
    aux = _validate_dof_group(auxiliary, total, f"unknown_auxiliary_{trace_name}")
    pre_set = set(pre)
    enc_set = set(enc)
    aux_set = set(aux)
    overlap = (pre_set & enc_set) | (pre_set & aux_set) | (enc_set & aux_set)
    if overlap:
        raise ValueError(
            f"{trace_name} DOF partition groups overlap on indices {sorted(overlap)}."
        )
    covered = pre_set | enc_set | aux_set
    if len(covered) != total:
        missing = sorted(set(range(total)) - covered)
        raise ValueError(
            f"{trace_name} DOF partition must cover every index in 0..{total - 1}; "
            f"missing {missing}."
        )
    return pre, enc, aux


def _polygon_panel_geometry(
    vertices: np.ndarray,
    *,
    expect_positive_area: bool,
    label: str,
) -> tuple[PanelGeometry2D, float]:
    """Validate one simple closed 2D polygon and build domain-outward panel geometry.

    Outer boundaries are traversed counter-clockwise (``signed_area2 > 0``) and
    inner holes are traversed clockwise (``signed_area2 < 0``). In both cases the
    right-hand normal ``(t_y, -t_x)`` points strictly outward from the bounded
    multiply-connected domain ``Omega``.
    """
    if vertices.ndim != 2 or vertices.shape[0] < 3 or vertices.shape[1] != 2:
        raise ValueError(f"{label} must have shape (N >= 3, 2); got {vertices.shape}.")
    successors = np.roll(vertices, -1, axis=0)
    edges = successors - vertices
    lengths = np.linalg.norm(edges, axis=1)
    scale = max(float(np.max(np.abs(vertices))), float(np.max(lengths)), 1.0e-300)
    tolerance = 64.0 * _EPSILON * scale
    if np.any(lengths <= tolerance):
        raise ValueError(f"{label} cannot contain zero-length panels.")
    area = signed_area2(vertices)
    area_tol = 128.0 * _EPSILON * scale * scale
    if abs(area) <= area_tol:
        raise ValueError(f"{label} must enclose a non-zero area.")
    if expect_positive_area and area < 0.0:
        raise ValueError(
            f"{label} must be oriented counter-clockwise (signed_area2 > 0); "
            f"got {area:.6e}."
        )
    if not expect_positive_area and area > 0.0:
        raise ValueError(
            f"{label} must be oriented clockwise (signed_area2 < 0); got {area:.6e}."
        )
    tangents = edges / lengths[:, None]
    previous = np.roll(tangents, 1, axis=0)
    if np.any(-np.sum(previous * tangents, axis=1) >= 1.0 - 64.0 * _EPSILON):
        raise ValueError(f"{label} cannot fold back at a vertex.")
    normals = np.stack((tangents[:, 1], -tangents[:, 0]), axis=1)
    geometry = PanelGeometry2D(vertices, tangents, normals, lengths)
    _validate_simple_polygon_edges(geometry, tolerance, label)
    return geometry, tolerance


def _validate_simple_polygon_edges(
    geometry: PanelGeometry2D,
    tolerance: float,
    label: str,
    /,
) -> None:
    count = geometry.lengths.shape[0]
    ends = geometry.starts + geometry.lengths[:, None] * geometry.tangents
    rows = np.arange(count)
    distances = segment_distances(
        geometry.starts[:, None, :],
        ends[:, None, :],
        geometry.starts[None, :, :],
        ends[None, :, :],
    )
    offset = (rows[None, :] - rows[:, None]) % count
    separated = (offset > 1) & (offset < count - 1)
    if np.any(separated & (distances <= tolerance)):
        raise ValueError(
            f"{label} must be a simple polygon; non-adjacent panels touch or cross."
        )


def _winding_numbers_2d(points: np.ndarray, geometry: PanelGeometry2D, /) -> np.ndarray:
    """Exact straight-panel winding number ``-D[1](x)`` for each point in ``points``."""
    _, start_w, end_w = segment_layer_moments(
        jnp.asarray(points[:, None, :], dtype=jnp.float64),
        jnp.asarray(geometry.starts[None, :, :], dtype=jnp.float64),
        jnp.asarray(geometry.tangents[None, :, :], dtype=jnp.float64),
        jnp.asarray(geometry.normals[None, :, :], dtype=jnp.float64),
        jnp.asarray(geometry.lengths[None, :], dtype=jnp.float64),
    )
    return -np.asarray(jnp.sum(start_w + end_w, axis=1), dtype=np.float64)


def _validate_component_disjointness(
    geometries: Sequence[PanelGeometry2D],
    tolerance: float,
    /,
) -> None:
    ends_list = [g.starts + g.lengths[:, None] * g.tangents for g in geometries]
    for left in range(len(geometries)):
        for right in range(left + 1, len(geometries)):
            dists = segment_distances(
                geometries[left].starts[:, None, :],
                ends_list[left][:, None, :],
                geometries[right].starts[None, :, :],
                ends_list[right][None, :, :],
            )
            if float(np.min(dists)) <= tolerance:
                raise ValueError(
                    "Multi-polygon boundary components must be strictly disjoint."
                )


def _validate_multi_polygon_2d(
    outer_raw: ConvertibleToArray,
    holes_raw: Sequence[ConvertibleToArray],
    /,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    if isinstance(holes_raw, (str, bytes)) or len(holes_raw) < 1:
        raise ValueError(
            "multi-polygon-2d requires a non-empty sequence of clockwise hole polygons."
        )
    outer_host = _host_finite_float64(outer_raw, "outer_vertices_2d")
    outer_geom, outer_tol = _polygon_panel_geometry(
        outer_host, expect_positive_area=True, label="outer_vertices_2d"
    )
    hole_hosts: list[np.ndarray] = []
    hole_geoms: list[PanelGeometry2D] = []
    max_tol = outer_tol
    for idx, raw_hole in enumerate(holes_raw):
        h_host = _host_finite_float64(raw_hole, f"hole_vertices_2d[{idx}]")
        h_geom, h_tol = _polygon_panel_geometry(
            h_host, expect_positive_area=False, label=f"hole_vertices_2d[{idx}]"
        )
        hole_hosts.append(h_host)
        hole_geoms.append(h_geom)
        max_tol = max(max_tol, h_tol)

    _validate_component_disjointness([outer_geom, *hole_geoms], max_tol)

    for idx, h_host in enumerate(hole_hosts):
        w_outer = _winding_numbers_2d(h_host, outer_geom)
        if not np.all(np.abs(w_outer - 1.0) < 0.5):
            raise ValueError(
                f"hole_vertices_2d[{idx}] must lie strictly inside outer_vertices_2d."
            )
        for other_idx, other_geom in enumerate(hole_geoms):
            if other_idx == idx:
                continue
            w_other = _winding_numbers_2d(h_host[:1], other_geom)
            if not np.all(np.abs(w_other) < 0.5):
                raise ValueError(
                    f"hole_vertices_2d[{idx}] cannot be nested inside "
                    f"hole_vertices_2d[{other_idx}]."
                )
    return outer_host, tuple(hole_hosts)


# ---------------------------------------------------------------------------
# Public Partition, Evidence, and Plan Containers
# ---------------------------------------------------------------------------


@final
class CalderonBoundaryPartition(StrictModule, NonTrainableState):
    """Disjoint, complete DOF partition of Dirichlet and Neumann Calderón traces."""

    __strict_contract__ = True

    num_dirichlet_dofs: int = eqx.field(static=True)
    num_neumann_dofs: int = eqx.field(static=True)
    prescribed_dirichlet: tuple[int, ...] = eqx.field(static=True)
    unknown_encoded_dirichlet: tuple[int, ...] = eqx.field(static=True)
    unknown_auxiliary_dirichlet: tuple[int, ...] = eqx.field(static=True)
    prescribed_neumann: tuple[int, ...] = eqx.field(static=True)
    unknown_encoded_neumann: tuple[int, ...] = eqx.field(static=True)
    unknown_auxiliary_neumann: tuple[int, ...] = eqx.field(static=True)
    partition_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        num_dirichlet_dofs: int,
        num_neumann_dofs: int,
        /,
        *,
        prescribed_dirichlet: Sequence[int] = (),
        unknown_encoded_dirichlet: Sequence[int] = (),
        unknown_auxiliary_dirichlet: Sequence[int] = (),
        prescribed_neumann: Sequence[int] = (),
        unknown_encoded_neumann: Sequence[int] = (),
        unknown_auxiliary_neumann: Sequence[int] = (),
    ) -> None:
        n_dir = positive_integer(num_dirichlet_dofs, "num_dirichlet_dofs")
        n_neu = positive_integer(num_neumann_dofs, "num_neumann_dofs")
        pre_d, enc_d, aux_d = _validate_dof_partition(
            n_dir,
            prescribed_dirichlet,
            unknown_encoded_dirichlet,
            unknown_auxiliary_dirichlet,
            "dirichlet",
        )
        pre_n, enc_n, aux_n = _validate_dof_partition(
            n_neu,
            prescribed_neumann,
            unknown_encoded_neumann,
            unknown_auxiliary_neumann,
            "neumann",
        )
        self.num_dirichlet_dofs = n_dir
        self.num_neumann_dofs = n_neu
        self.prescribed_dirichlet = pre_d
        self.unknown_encoded_dirichlet = enc_d
        self.unknown_auxiliary_dirichlet = aux_d
        self.prescribed_neumann = pre_n
        self.unknown_encoded_neumann = enc_n
        self.unknown_auxiliary_neumann = aux_n
        self.partition_id = canonical_fingerprint(
            {
                "kind": "calderon-boundary-partition",
                "num_dirichlet_dofs": n_dir,
                "num_neumann_dofs": n_neu,
                "prescribed_dirichlet": pre_d,
                "unknown_encoded_dirichlet": enc_d,
                "unknown_auxiliary_dirichlet": aux_d,
                "prescribed_neumann": pre_n,
                "unknown_encoded_neumann": enc_n,
                "unknown_auxiliary_neumann": aux_n,
            }
        )


@final
class CalderonBridgeEvidence(StrictModule, NonTrainableState):
    """Operator-identity and lift-gate audit evidence for one Calderón Global Relation plan."""

    __strict_contract__ = True

    constant_harmonic_defect: Float64[Scalar]
    linear_harmonic_defect: Float64[Scalar]
    identity_certified: Bool[Scalar]
    gate_defect: float = eqx.field(static=True)
    gate_certified: bool = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    boundary_dofs: int = eqx.field(static=True)
    dirichlet_dofs: int = eqx.field(static=True)
    neumann_dofs: int = eqx.field(static=True)
    panel_count: int = eqx.field(static=True)
    equation_count: int = eqx.field(static=True)
    geometry_kind: CalderonGeometryKind = eqx.field(static=True)
    kernel_family: CalderonKernelFamily = eqx.field(static=True)
    newton_quadrature_order: int = eqx.field(static=True)
    evidence_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        constant_harmonic_defect: float,
        linear_harmonic_defect: float,
        identity_certified: bool,
        tolerance: float,
        boundary_dofs: int,
        dirichlet_dofs: int,
        neumann_dofs: int,
        panel_count: int,
        equation_count: int,
        geometry_kind: CalderonGeometryKind,
        kernel_family: CalderonKernelFamily,
        newton_quadrature_order: int,
        gate_defect: float = 0.0,
        gate_certified: bool = True,
    ) -> None:
        const_def = finite_real_scalar(
            constant_harmonic_defect, "constant_harmonic_defect"
        )
        lin_def = finite_real_scalar(linear_harmonic_defect, "linear_harmonic_defect")
        g_def = finite_real_scalar(gate_defect, "gate_defect")
        tol = finite_real_scalar(tolerance, "tolerance")
        if const_def < 0.0 or lin_def < 0.0 or g_def < 0.0 or tol < 0.0:
            raise ValueError("Defects and tolerance must be nonnegative.")
        if not isinstance(identity_certified, bool):
            raise TypeError("identity_certified must be boolean.")
        if not isinstance(gate_certified, bool):
            raise TypeError("gate_certified must be boolean.")
        geom = parse(geometry_kind, CalderonGeometryKind, "geometry_kind")
        kern = parse(kernel_family, CalderonKernelFamily, "kernel_family")
        b_dofs = positive_integer(boundary_dofs, "boundary_dofs")
        d_dofs = positive_integer(dirichlet_dofs, "dirichlet_dofs")
        n_dofs = positive_integer(neumann_dofs, "neumann_dofs")
        panels = positive_integer(panel_count, "panel_count")
        eqs = positive_integer(equation_count, "equation_count")
        nq = positive_integer(newton_quadrature_order, "newton_quadrature_order")

        self.constant_harmonic_defect = jnp.asarray(const_def, dtype=jnp.float64)
        self.linear_harmonic_defect = jnp.asarray(lin_def, dtype=jnp.float64)
        self.identity_certified = jnp.asarray(identity_certified, dtype=jnp.bool_)
        self.gate_defect = g_def
        self.gate_certified = gate_certified
        self.tolerance = tol
        self.boundary_dofs = b_dofs
        self.dirichlet_dofs = d_dofs
        self.neumann_dofs = n_dofs
        self.panel_count = panels
        self.equation_count = eqs
        self.geometry_kind = geom
        self.kernel_family = kern
        self.newton_quadrature_order = nq
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "calderon-bridge-evidence",
                "geometry_kind": geom,
                "kernel_family": kern,
                "boundary_dofs": b_dofs,
                "dirichlet_dofs": d_dofs,
                "neumann_dofs": n_dofs,
                "panel_count": panels,
                "equation_count": eqs,
                "newton_quadrature_order": nq,
                "tolerance": tol,
                "constant_harmonic_defect": const_def,
                "linear_harmonic_defect": lin_def,
                "identity_certified": identity_certified,
                "gate_defect": g_def,
                "gate_certified": gate_certified,
            }
        )


class _ResolvedPlanGeometry(NamedTuple):
    galerkin_2d: ScalarLaplaceGalerkin2D | None
    outer_vertices_2d: Array | None
    hole_vertices_2d: tuple[Array, ...]
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None
    calderon_3d: ScalarCalderonGalerkin3D | None
    kernel_family: CalderonKernelFamily
    kernel_parameter: float
    spatial_dim: int
    dirichlet_dofs: int
    neumann_dofs: int
    panel_count: int
    geometry_fingerprint: dict[str, Any]


def _check_dof_budget_and_partition(
    dirichlet_dofs: int,
    neumann_dofs: int,
    partition: CalderonBoundaryPartition,
    max_boundary_dofs: int,
    /,
) -> None:
    boundary_dofs = dirichlet_dofs + neumann_dofs
    if boundary_dofs > max_boundary_dofs:
        raise ValueError(
            f"Total boundary DOFs ({boundary_dofs} = {dirichlet_dofs} + {neumann_dofs}) "
            f"exceed max_boundary_dofs={max_boundary_dofs}."
        )
    if partition.num_dirichlet_dofs != dirichlet_dofs:
        raise ValueError(
            f"partition.num_dirichlet_dofs ({partition.num_dirichlet_dofs}) must match "
            f"geometry Dirichlet DOF count ({dirichlet_dofs})."
        )
    if partition.num_neumann_dofs != neumann_dofs:
        raise ValueError(
            f"partition.num_neumann_dofs ({partition.num_neumann_dofs}) must match "
            f"geometry Neumann DOF count ({neumann_dofs})."
        )


def _resolve_polygon_2d_plan(
    *,
    galerkin_2d: ScalarLaplaceGalerkin2D | ClosedPolygonalCurve2D | None,
    outer_vertices_2d: ConvertibleToArray | None,
    hole_vertices_2d: Sequence[ConvertibleToArray],
    calderon_3d: ClosedScalarCalderon3D | ScalarCalderonGalerkin3D | MeshRegion | None,
    kernel_3d: ScalarKernelFamily3D | None,
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None,
    policy_3d: LaplaceSingleLayerDP0GalerkinPolicy3D | None,
    include_adjoint_double_layer: bool,
    partition: CalderonBoundaryPartition,
    max_boundary_dofs: int,
) -> _ResolvedPlanGeometry:
    if (
        outer_vertices_2d is not None
        or len(hole_vertices_2d) > 0
        or calderon_3d is not None
        or kernel_3d is not None
        or policy_3d is not None
    ):
        raise ValueError(
            "geometry_kind='polygon-2d' only accepts galerkin_2d and optional policy_2d."
        )
    if include_adjoint_double_layer:
        raise ValueError(
            "include_adjoint_double_layer=True is only supported for 'surface-mesh-3d'."
        )
    if galerkin_2d is None:
        raise ValueError(
            "geometry_kind='polygon-2d' requires galerkin_2d "
            "(ScalarLaplaceGalerkin2D or ClosedPolygonalCurve2D)."
        )
    if isinstance(galerkin_2d, ScalarLaplaceGalerkin2D):
        if policy_2d is not None:
            raise ValueError(
                "policy_2d cannot be passed when galerkin_2d is already prepared."
            )
        n_dir = galerkin_2d.curve.vertex_count
        n_neu = galerkin_2d.curve.panel_count
        _check_dof_budget_and_partition(n_dir, n_neu, partition, max_boundary_dofs)
        prepared_2d = galerkin_2d
    else:
        n_dir = galerkin_2d.vertex_count
        n_neu = galerkin_2d.panel_count
        _check_dof_budget_and_partition(n_dir, n_neu, partition, max_boundary_dofs)
        prepared_2d = prepare_scalar_laplace_galerkin_2d(galerkin_2d, policy=policy_2d)
    if not bool(prepared_2d.report.accuracy_supported):
        raise ValueError("Prepared 2D Galerkin operator failed quadrature certification.")
    return _ResolvedPlanGeometry(
        galerkin_2d=prepared_2d,
        outer_vertices_2d=None,
        hole_vertices_2d=(),
        policy_2d=prepared_2d.policy,
        calderon_3d=None,
        kernel_family="laplace",
        kernel_parameter=0.0,
        spatial_dim=2,
        dirichlet_dofs=n_dir,
        neumann_dofs=n_neu,
        panel_count=n_neu,
        geometry_fingerprint={"prepared_2d_id": prepared_2d.prepared_id},
    )


def _resolve_multi_polygon_2d_plan(
    *,
    galerkin_2d: ScalarLaplaceGalerkin2D | ClosedPolygonalCurve2D | None,
    outer_vertices_2d: ConvertibleToArray | None,
    hole_vertices_2d: Sequence[ConvertibleToArray],
    calderon_3d: ClosedScalarCalderon3D | ScalarCalderonGalerkin3D | MeshRegion | None,
    kernel_3d: ScalarKernelFamily3D | None,
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None,
    policy_3d: LaplaceSingleLayerDP0GalerkinPolicy3D | None,
    include_adjoint_double_layer: bool,
    partition: CalderonBoundaryPartition,
    max_boundary_dofs: int,
) -> _ResolvedPlanGeometry:
    if (
        galerkin_2d is not None
        or calderon_3d is not None
        or kernel_3d is not None
        or policy_3d is not None
    ):
        raise ValueError(
            "geometry_kind='multi-polygon-2d' only accepts outer_vertices_2d, "
            "hole_vertices_2d, and optional policy_2d."
        )
    if include_adjoint_double_layer:
        raise ValueError(
            "include_adjoint_double_layer=True is only supported for 'surface-mesh-3d'."
        )
    if outer_vertices_2d is None:
        raise ValueError(
            "geometry_kind='multi-polygon-2d' requires outer_vertices_2d and hole_vertices_2d."
        )
    outer_host, hole_hosts = _validate_multi_polygon_2d(
        outer_vertices_2d, hole_vertices_2d
    )
    total_vertices = outer_host.shape[0] + sum(h.shape[0] for h in hole_hosts)
    _check_dof_budget_and_partition(
        total_vertices, total_vertices, partition, max_boundary_dofs
    )
    selected_policy = ScalarLaplaceGalerkinPolicy2D() if policy_2d is None else policy_2d
    outer_jnp = jnp.asarray(outer_host, dtype=jnp.float64)
    holes_jnp = tuple(jnp.asarray(h, dtype=jnp.float64) for h in hole_hosts)
    return _ResolvedPlanGeometry(
        galerkin_2d=None,
        outer_vertices_2d=outer_jnp,
        hole_vertices_2d=holes_jnp,
        policy_2d=selected_policy,
        calderon_3d=None,
        kernel_family="laplace",
        kernel_parameter=0.0,
        spatial_dim=2,
        dirichlet_dofs=total_vertices,
        neumann_dofs=total_vertices,
        panel_count=total_vertices,
        geometry_fingerprint={
            "outer_vertices": array_tree_fingerprint(outer_jnp),
            "hole_vertices": [array_tree_fingerprint(h) for h in holes_jnp],
            "policy_2d_id": selected_policy.policy_id,
        },
    )


def _validate_real_kernel_3d(kernel: ScalarKernelFamily3D, /) -> CalderonKernelFamily:
    match kernel.family:
        case "laplace":
            return "laplace"
        case "modified-helmholtz":
            return "modified-helmholtz"
        case "outgoing-helmholtz":
            raise ValueError(
                "CalderonGlobalRelationPlan supports real-valued 'laplace' and "
                "'modified-helmholtz' 3D kernels; 'outgoing-helmholtz' is complex-valued."
            )
        case invalid:
            assert_never(invalid)


def _resolve_surface_mesh_3d_plan(
    *,
    galerkin_2d: ScalarLaplaceGalerkin2D | ClosedPolygonalCurve2D | None,
    outer_vertices_2d: ConvertibleToArray | None,
    hole_vertices_2d: Sequence[ConvertibleToArray],
    calderon_3d: ClosedScalarCalderon3D | ScalarCalderonGalerkin3D | MeshRegion | None,
    kernel_3d: ScalarKernelFamily3D | None,
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None,
    policy_3d: LaplaceSingleLayerDP0GalerkinPolicy3D | None,
    partition: CalderonBoundaryPartition,
    max_boundary_dofs: int,
) -> _ResolvedPlanGeometry:
    if (
        galerkin_2d is not None
        or outer_vertices_2d is not None
        or len(hole_vertices_2d) > 0
        or policy_2d is not None
    ):
        raise ValueError(
            "geometry_kind='surface-mesh-3d' only accepts calderon_3d, "
            "optional kernel_3d, and optional policy_3d."
        )
    if calderon_3d is None:
        raise ValueError(
            "geometry_kind='surface-mesh-3d' requires calderon_3d "
            "(ClosedScalarCalderon3D, ScalarCalderonGalerkin3D, or MeshRegion)."
        )
    if isinstance(calderon_3d, MeshRegion):
        family = ScalarKernelFamily3D.laplace() if kernel_3d is None else kernel_3d
        kernel_name = _validate_real_kernel_3d(family)
        n_dir = calderon_3d.triangle_mesh.vertices.shape[0]
        n_neu = calderon_3d.triangle_mesh.faces.shape[0]
        _check_dof_budget_and_partition(n_dir, n_neu, partition, max_boundary_dofs)
        prepared_3d = prepare_scalar_calderon_3d(
            calderon_3d, kernel=family, policy=policy_3d
        )
    else:
        if kernel_3d is not None or policy_3d is not None:
            raise ValueError(
                "kernel_3d and policy_3d cannot be passed when calderon_3d is already prepared."
            )
        prepared_3d = (
            calderon_3d.calderon
            if isinstance(calderon_3d, ClosedScalarCalderon3D)
            else calderon_3d
        )
        kernel_name = _validate_real_kernel_3d(prepared_3d.kernel)
        n_dir = prepared_3d.spaces.vertex_count
        n_neu = prepared_3d.spaces.face_count
        _check_dof_budget_and_partition(n_dir, n_neu, partition, max_boundary_dofs)

    if not bool(prepared_3d.dp0_calderon.assembly_report.accuracy_supported):
        raise ValueError("Prepared 3D Calderon operator failed quadrature certification.")
    return _ResolvedPlanGeometry(
        galerkin_2d=None,
        outer_vertices_2d=None,
        hole_vertices_2d=(),
        policy_2d=None,
        calderon_3d=prepared_3d,
        kernel_family=kernel_name,
        kernel_parameter=prepared_3d.kernel.parameter,
        spatial_dim=3,
        dirichlet_dofs=n_dir,
        neumann_dofs=n_neu,
        panel_count=n_neu,
        geometry_fingerprint={"prepared_3d_id": prepared_3d.prepared_id},
    )


class _ValidatedCalderonScalars(NamedTuple):
    geometry_kind: CalderonGeometryKind
    rule: CompletionRule
    newton_quadrature_order: int
    trace_quadrature_order: int
    max_boundary_dofs: int
    annihilator_rcond: float


def _validate_calderon_plan_scalars(
    *,
    geometry_kind: CalderonGeometryKind,
    rule: CompletionRule,
    is_linear: bool,
    include_adjoint_double_layer: bool,
    verify_gate: bool,
    newton_quadrature_order: int,
    trace_quadrature_order: int,
    max_boundary_dofs: int,
    annihilator_rcond: float,
) -> _ValidatedCalderonScalars:
    kind = parse(geometry_kind, CalderonGeometryKind, "geometry_kind")
    rule_ = parse(rule, CompletionRule, "rule")
    if not isinstance(is_linear, bool):
        raise TypeError("is_linear must be boolean.")
    if not isinstance(include_adjoint_double_layer, bool):
        raise TypeError("include_adjoint_double_layer must be boolean.")
    if not isinstance(verify_gate, bool):
        raise TypeError("verify_gate must be boolean.")
    nq_order = positive_integer(newton_quadrature_order, "newton_quadrature_order")
    if nq_order < 2:
        raise ValueError("newton_quadrature_order must be at least 2.")
    tq_order = positive_integer(trace_quadrature_order, "trace_quadrature_order")
    max_dofs = positive_integer(max_boundary_dofs, "max_boundary_dofs")
    rcond = finite_real_scalar(annihilator_rcond, "annihilator_rcond")
    if not 0.0 <= rcond < 1.0:
        raise ValueError("annihilator_rcond must lie in [0, 1).")
    return _ValidatedCalderonScalars(
        geometry_kind=kind,
        rule=rule_,
        newton_quadrature_order=nq_order,
        trace_quadrature_order=tq_order,
        max_boundary_dofs=max_dofs,
        annihilator_rcond=rcond,
    )


def _resolve_calderon_geometry(
    *,
    geometry_kind: CalderonGeometryKind,
    galerkin_2d: ScalarLaplaceGalerkin2D | ClosedPolygonalCurve2D | None,
    outer_vertices_2d: ConvertibleToArray | None,
    hole_vertices_2d: Sequence[ConvertibleToArray],
    calderon_3d: ClosedScalarCalderon3D | ScalarCalderonGalerkin3D | MeshRegion | None,
    kernel_3d: ScalarKernelFamily3D | None,
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None,
    policy_3d: LaplaceSingleLayerDP0GalerkinPolicy3D | None,
    include_adjoint_double_layer: bool,
    partition: CalderonBoundaryPartition,
    max_boundary_dofs: int,
) -> _ResolvedPlanGeometry:
    match geometry_kind:
        case "polygon-2d":
            return _resolve_polygon_2d_plan(
                galerkin_2d=galerkin_2d,
                outer_vertices_2d=outer_vertices_2d,
                hole_vertices_2d=hole_vertices_2d,
                calderon_3d=calderon_3d,
                kernel_3d=kernel_3d,
                policy_2d=policy_2d,
                policy_3d=policy_3d,
                include_adjoint_double_layer=include_adjoint_double_layer,
                partition=partition,
                max_boundary_dofs=max_boundary_dofs,
            )
        case "multi-polygon-2d":
            return _resolve_multi_polygon_2d_plan(
                galerkin_2d=galerkin_2d,
                outer_vertices_2d=outer_vertices_2d,
                hole_vertices_2d=hole_vertices_2d,
                calderon_3d=calderon_3d,
                kernel_3d=kernel_3d,
                policy_2d=policy_2d,
                policy_3d=policy_3d,
                include_adjoint_double_layer=include_adjoint_double_layer,
                partition=partition,
                max_boundary_dofs=max_boundary_dofs,
            )
        case "surface-mesh-3d":
            return _resolve_surface_mesh_3d_plan(
                galerkin_2d=galerkin_2d,
                outer_vertices_2d=outer_vertices_2d,
                hole_vertices_2d=hole_vertices_2d,
                calderon_3d=calderon_3d,
                kernel_3d=kernel_3d,
                policy_2d=policy_2d,
                policy_3d=policy_3d,
                partition=partition,
                max_boundary_dofs=max_boundary_dofs,
            )
        case invalid:
            assert_never(invalid)


@final
class CalderonGlobalRelationPlan(StrictModule, NonTrainableState):
    """Declarative plan bridging native Calderón BEM operators to Global Relations."""

    __strict_contract__ = True

    geometry_kind: CalderonGeometryKind = eqx.field(static=True)
    partition: CalderonBoundaryPartition
    lift: AbstractAffineTraceLift
    volume_coords: Float64[_VolumePointDim, _CoordDim]
    volume_weights: Float64[_VolumePointDim]
    galerkin_2d: ScalarLaplaceGalerkin2D | None
    outer_vertices_2d: Array | None
    hole_vertices_2d: tuple[Array, ...]
    policy_2d: ScalarLaplaceGalerkinPolicy2D | None
    calderon_3d: ScalarCalderonGalerkin3D | None
    rule: CompletionRule = eqx.field(static=True)
    is_linear: bool = eqx.field(static=True)
    include_adjoint_double_layer: bool = eqx.field(static=True)
    verify_gate: bool = eqx.field(static=True)
    newton_quadrature_order: int = eqx.field(static=True)
    trace_quadrature_order: int = eqx.field(static=True)
    max_boundary_dofs: int = eqx.field(static=True)
    annihilator_rcond: float = eqx.field(static=True)
    kernel_family: CalderonKernelFamily = eqx.field(static=True)
    kernel_parameter: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    dirichlet_dofs: int = eqx.field(static=True)
    neumann_dofs: int = eqx.field(static=True)
    panel_count: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        geometry_kind: CalderonGeometryKind,
        partition: CalderonBoundaryPartition,
        lift: AbstractAffineTraceLift,
        volume_coords: ConvertibleToArray,
        volume_weights: ConvertibleToArray,
        galerkin_2d: ScalarLaplaceGalerkin2D | ClosedPolygonalCurve2D | None = None,
        outer_vertices_2d: ConvertibleToArray | None = None,
        hole_vertices_2d: Sequence[ConvertibleToArray] = (),
        calderon_3d: (
            ClosedScalarCalderon3D | ScalarCalderonGalerkin3D | MeshRegion | None
        ) = None,
        kernel_3d: ScalarKernelFamily3D | None = None,
        policy_2d: ScalarLaplaceGalerkinPolicy2D | None = None,
        policy_3d: LaplaceSingleLayerDP0GalerkinPolicy3D | None = None,
        rule: CompletionRule = "least-squares",
        is_linear: bool = False,
        include_adjoint_double_layer: bool = False,
        verify_gate: bool = True,
        newton_quadrature_order: int = 4,
        trace_quadrature_order: int = 6,
        max_boundary_dofs: int = 2048,
        annihilator_rcond: float = 1e-12,
    ) -> None:
        scalars = _validate_calderon_plan_scalars(
            geometry_kind=geometry_kind,
            rule=rule,
            is_linear=is_linear,
            include_adjoint_double_layer=include_adjoint_double_layer,
            verify_gate=verify_gate,
            newton_quadrature_order=newton_quadrature_order,
            trace_quadrature_order=trace_quadrature_order,
            max_boundary_dofs=max_boundary_dofs,
            annihilator_rcond=annihilator_rcond,
        )
        if lift.num_unknowns > scalars.max_boundary_dofs:
            raise ValueError(
                f"lift.num_unknowns ({lift.num_unknowns}) exceeds "
                f"max_boundary_dofs={scalars.max_boundary_dofs}."
            )
        vc_host = _host_finite_float64(volume_coords, "volume_coords")
        vw_host = _host_finite_float64(volume_weights, "volume_weights")
        scope = Scope()
        vc_arr = as_array(
            vc_host, Float64[_VolumePointDim, _CoordDim], "volume_coords", scope=scope
        )
        vw_arr = as_array(
            vw_host, Float64[_VolumePointDim], "volume_weights", scope=scope
        )
        resolved = _resolve_calderon_geometry(
            geometry_kind=scalars.geometry_kind,
            galerkin_2d=galerkin_2d,
            outer_vertices_2d=outer_vertices_2d,
            hole_vertices_2d=hole_vertices_2d,
            calderon_3d=calderon_3d,
            kernel_3d=kernel_3d,
            policy_2d=policy_2d,
            policy_3d=policy_3d,
            include_adjoint_double_layer=include_adjoint_double_layer,
            partition=partition,
            max_boundary_dofs=scalars.max_boundary_dofs,
        )
        if lift.spatial_dim != resolved.spatial_dim:
            raise ValueError(
                f"lift.spatial_dim ({lift.spatial_dim}) must match geometry "
                f"spatial_dim ({resolved.spatial_dim})."
            )
        if vc_arr.shape[1] != resolved.spatial_dim:
            raise ValueError(
                f"volume_coords trailing dimension ({vc_arr.shape[1]}) must match "
                f"geometry spatial_dim ({resolved.spatial_dim})."
            )

        self.geometry_kind = scalars.geometry_kind
        self.partition = partition
        self.lift = lift
        self.volume_coords = vc_arr
        self.volume_weights = vw_arr
        self.galerkin_2d = resolved.galerkin_2d
        self.outer_vertices_2d = resolved.outer_vertices_2d
        self.hole_vertices_2d = resolved.hole_vertices_2d
        self.policy_2d = resolved.policy_2d
        self.calderon_3d = resolved.calderon_3d
        self.rule = scalars.rule
        self.is_linear = is_linear
        self.include_adjoint_double_layer = include_adjoint_double_layer
        self.verify_gate = verify_gate
        self.newton_quadrature_order = scalars.newton_quadrature_order
        self.trace_quadrature_order = scalars.trace_quadrature_order
        self.max_boundary_dofs = scalars.max_boundary_dofs
        self.annihilator_rcond = scalars.annihilator_rcond
        self.kernel_family = resolved.kernel_family
        self.kernel_parameter = resolved.kernel_parameter
        self.spatial_dim = resolved.spatial_dim
        self.dirichlet_dofs = resolved.dirichlet_dofs
        self.neumann_dofs = resolved.neumann_dofs
        self.panel_count = resolved.panel_count
        self.plan_id = canonical_fingerprint(
            {
                "kind": "calderon-global-relation-plan",
                "geometry_kind": scalars.geometry_kind,
                "geometry": resolved.geometry_fingerprint,
                "partition_id": partition.partition_id,
                "lift_id": lift.lift_id,
                "volume": array_tree_fingerprint((vc_arr, vw_arr)),
                "rule": scalars.rule,
                "is_linear": is_linear,
                "include_adjoint_double_layer": include_adjoint_double_layer,
                "verify_gate": verify_gate,
                "newton_quadrature_order": scalars.newton_quadrature_order,
                "trace_quadrature_order": scalars.trace_quadrature_order,
                "max_boundary_dofs": scalars.max_boundary_dofs,
                "annihilator_rcond": scalars.annihilator_rcond,
                "kernel_family": resolved.kernel_family,
                "kernel_parameter": resolved.kernel_parameter,
            }
        )


# ---------------------------------------------------------------------------
# Host Calderón Assembly (2D Polygon, 2D Multi-Polygon, 3D Surface Mesh)
# ---------------------------------------------------------------------------


class _AssembledCalderonSystem(NamedTuple):
    a0: np.ndarray
    a1: np.ndarray
    w_newton: np.ndarray
    vertices: np.ndarray
    panel_normals: np.ndarray
    panel_quad_points: np.ndarray
    panel_quad_weights: np.ndarray
    const_scale: float
    kernel_sigma: float


def _panel_quad_rule_2d(
    geometry: PanelGeometry2D,
    order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    points, arc_weights, _ = regular_panel_rule(geometry, order)
    normalized = arc_weights / geometry.lengths[:, None]
    return points, normalized


def _newton_potential_2d(
    geometry: PanelGeometry2D,
    volume_coords: np.ndarray,
    volume_weights: np.ndarray,
    /,
) -> np.ndarray:
    """Exact Galerkin-tested 2D Newton potential ``W[i, q] = w_q ∫_{panel_i} G(x, y_q) ds_x``."""
    n_panels = geometry.lengths.shape[0]
    n_vol = volume_coords.shape[0]
    out = np.empty((n_panels, n_vol), dtype=np.float64)
    starts_j = jnp.asarray(geometry.starts[:, None, :], dtype=jnp.float64)
    tangents_j = jnp.asarray(geometry.tangents[:, None, :], dtype=jnp.float64)
    normals_j = jnp.asarray(geometry.normals[:, None, :], dtype=jnp.float64)
    lengths_j = jnp.asarray(geometry.lengths[:, None], dtype=jnp.float64)
    for start in range(0, n_vol, _NEWTON_2D_CHUNK):
        stop = min(start + _NEWTON_2D_CHUNK, n_vol)
        targets_j = jnp.asarray(volume_coords[None, start:stop, :], dtype=jnp.float64)
        single, _, _ = segment_layer_moments(
            targets_j, starts_j, tangents_j, normals_j, lengths_j
        )
        out[:, start:stop] = (
            np.asarray(single, dtype=np.float64) * volume_weights[None, start:stop]
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("2D Newton potential assembly produced non-finite entries.")
    return out


def _assemble_polygon_2d(plan: CalderonGlobalRelationPlan, /) -> _AssembledCalderonSystem:
    galerkin = plan.galerkin_2d
    if galerkin is None:
        raise RuntimeError("polygon-2d plan lost its ScalarLaplaceGalerkin2D.")
    curve = galerkin.curve
    n_dir = curve.vertex_count
    n_neu = curve.panel_count
    mat_policy = _dense_policy(n_neu, max(n_dir, n_neu))
    v_mat = np.asarray(materialize(galerkin.single_layer, mat_policy), dtype=np.float64)
    k_mat = np.asarray(materialize(galerkin.double_layer, mat_policy), dtype=np.float64)
    m_mat = np.asarray(
        materialize(galerkin.spaces.mixed_mass, mat_policy), dtype=np.float64
    )
    a0 = 0.5 * m_mat + k_mat
    a1 = -v_mat
    vertices = np.asarray(curve.vertices, dtype=np.float64)
    normals = np.asarray(curve.normals, dtype=np.float64)
    geometry = PanelGeometry2D(
        starts=vertices,
        tangents=np.asarray(curve.tangents, dtype=np.float64),
        normals=normals,
        lengths=np.asarray(curve.lengths, dtype=np.float64),
    )
    vol_coords = np.asarray(plan.volume_coords, dtype=np.float64)
    vol_weights = np.asarray(plan.volume_weights, dtype=np.float64)
    w_newton = _newton_potential_2d(geometry, vol_coords, vol_weights)
    quad_pts, quad_wts = _panel_quad_rule_2d(geometry, plan.trace_quadrature_order)
    const_scale = max(float(np.linalg.norm(0.5 * m_mat @ np.ones(n_dir))), 1.0)
    return _AssembledCalderonSystem(
        a0=a0,
        a1=a1,
        w_newton=w_newton,
        vertices=vertices,
        panel_normals=normals,
        panel_quad_points=quad_pts,
        panel_quad_weights=quad_wts,
        const_scale=const_scale,
        kernel_sigma=0.0,
    )


def _assemble_multi_polygon_2d(
    plan: CalderonGlobalRelationPlan, /
) -> _AssembledCalderonSystem:
    if plan.outer_vertices_2d is None or plan.policy_2d is None:
        raise RuntimeError("multi-polygon-2d plan lost its polygon vertices or policy.")
    policy = plan.policy_2d
    comp_vertices: list[np.ndarray] = [
        np.asarray(plan.outer_vertices_2d, dtype=np.float64),
        *(np.asarray(h, dtype=np.float64) for h in plan.hole_vertices_2d),
    ]
    comp_is_outer = [True, *(False for _ in plan.hole_vertices_2d)]
    n_total = sum(v.shape[0] for v in comp_vertices)

    v_mat = np.zeros((n_total, n_total), dtype=np.float64)
    k_mat = np.zeros((n_total, n_total), dtype=np.float64)
    m_mat = np.zeros((n_total, n_total), dtype=np.float64)
    geoms: list[PanelGeometry2D] = []
    panel_verts_list: list[np.ndarray] = []
    offsets: list[tuple[int, int]] = []

    cursor = 0
    for idx, (verts, is_outer) in enumerate(
        zip(comp_vertices, comp_is_outer, strict=True)
    ):
        count = verts.shape[0]
        geom, _ = _polygon_panel_geometry(
            verts, expect_positive_area=is_outer, label=f"component[{idx}]"
        )
        geoms.append(geom)
        curve = ClosedPolygonalCurve2D(verts, source_id=f"multi-polygon-component-{idx}")
        gal = prepare_scalar_laplace_galerkin_2d(curve, policy=policy)
        if not bool(gal.report.accuracy_supported):
            raise ValueError(
                f"Component {idx} Galerkin operator failed quadrature certification."
            )
        mat_pol = _dense_policy(count, count)
        sl = slice(cursor, cursor + count)
        v_mat[sl, sl] = np.asarray(
            materialize(gal.single_layer, mat_pol), dtype=np.float64
        )
        k_block = np.asarray(materialize(gal.double_layer, mat_pol), dtype=np.float64)
        # ClosedPolygonalCurve2D flips CW hole normals outward of the hole; negate K_c
        # so the source normal points outward from Omega (into the hole).
        k_mat[sl, sl] = k_block if is_outer else -k_block
        m_mat[sl, sl] = np.asarray(
            materialize(gal.spaces.mixed_mass, mat_pol), dtype=np.float64
        )
        local_idx = np.arange(count, dtype=np.int64)
        panel_verts_list.append(
            cursor + np.stack((local_idx, (local_idx + 1) % count), axis=1)
        )
        offsets.append((cursor, cursor + count))
        cursor += count

    all_geom = PanelGeometry2D(
        starts=np.concatenate([g.starts for g in geoms], axis=0),
        tangents=np.concatenate([g.tangents for g in geoms], axis=0),
        normals=np.concatenate([g.normals for g in geoms], axis=0),
        lengths=np.concatenate([g.lengths for g in geoms], axis=0),
    )
    panel_verts = np.concatenate(panel_verts_list, axis=0)
    _assemble_cross_component_blocks_2d(
        all_geom, panel_verts, offsets, policy, v_mat, k_mat
    )

    vol_coords = np.asarray(plan.volume_coords, dtype=np.float64)
    vol_weights = np.asarray(plan.volume_weights, dtype=np.float64)
    w_newton = _newton_potential_2d(all_geom, vol_coords, vol_weights)
    quad_pts, quad_wts = _panel_quad_rule_2d(all_geom, plan.trace_quadrature_order)
    const_scale = max(float(np.linalg.norm(0.5 * m_mat @ np.ones(n_total))), 1.0)
    return _AssembledCalderonSystem(
        a0=0.5 * m_mat + k_mat,
        a1=-v_mat,
        w_newton=w_newton,
        vertices=all_geom.starts,
        panel_normals=all_geom.normals,
        panel_quad_points=quad_pts,
        panel_quad_weights=quad_wts,
        const_scale=const_scale,
        kernel_sigma=0.0,
    )


def _unit_kronrod_rule_2d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rule = gauss_kronrod_data(_KRONROD_ORDER_2D)
    if rule.embedded_weights is None:
        raise RuntimeError("Gauss--Kronrod rule has no embedded Gauss weights.")
    nodes = np.asarray(rule.nodes, dtype=np.float64)
    return (
        0.5 * (nodes + 1.0),
        0.5 * np.asarray(rule.weights, dtype=np.float64),
        0.5 * np.asarray(rule.embedded_weights, dtype=np.float64),
    )


def _eval_and_certify_cross_regular_block_2d(
    geometry: PanelGeometry2D,
    rule: tuple[np.ndarray, np.ndarray, np.ndarray],
    kronrod_rule: tuple[np.ndarray, np.ndarray, np.ndarray],
    rows: np.ndarray,
    regular_block: np.ndarray,
    tolerance: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate regular cross-component pairs on ``rows`` and certify via Kronrod."""
    points, weights, hats = rule
    nodes_gk, kronrod_w, gauss_w = kronrod_rule
    active_j = jnp.asarray(regular_block, dtype=jnp.bool_)
    args = (
        jnp.asarray(points[rows], dtype=jnp.float64),
        jnp.asarray(weights[rows], dtype=jnp.float64),
        jnp.asarray(points, dtype=jnp.float64),
        jnp.asarray(weights, dtype=jnp.float64),
        jnp.asarray(geometry.normals, dtype=jnp.float64),
    )
    single_rule = np.asarray(
        regular_pair_values(
            *args,
            jnp.ones((hats.shape[0], 1), dtype=jnp.float64),
            active_j,
            "single",
        ),
        dtype=np.float64,
    )[..., 0]
    double_rule = np.asarray(
        regular_pair_values(
            *args,
            jnp.asarray(hats, dtype=jnp.float64),
            active_j,
            "double",
        ),
        dtype=np.float64,
    )
    lengths = geometry.lengths
    locations = (
        geometry.starts[rows][:, None, :]
        + (nodes_gk[None, :] * lengths[rows][:, None])[..., None]
        * geometry.tangents[rows][:, None, :]
    )
    s_mom, start_mom, end_mom = segment_layer_moments(
        jnp.asarray(locations[:, :, None, :], dtype=jnp.float64),
        jnp.asarray(geometry.starts[None, None, :, :], dtype=jnp.float64),
        jnp.asarray(geometry.tangents[None, None, :, :], dtype=jnp.float64),
        jnp.asarray(geometry.normals[None, None, :, :], dtype=jnp.float64),
        jnp.asarray(lengths[None, None, :], dtype=jnp.float64),
    )
    moments = np.stack(
        (
            np.asarray(s_mom, dtype=np.float64),
            np.asarray(start_mom, dtype=np.float64),
            np.asarray(end_mom, dtype=np.float64),
        ),
        axis=-1,
    )
    moments = np.where(regular_block[:, None, :, None], moments, 0.0)
    test_lengths = lengths[rows][:, None, None]
    kronrod_val = test_lengths * ein.contract("n,rnck->rck", kronrod_w, moments)
    gauss_val = test_lengths * ein.contract("n,rnck->rck", gauss_w, moments)
    pair_scale = lengths[rows][:, None] * lengths[None, :]
    ref_err = np.maximum(
        np.abs(kronrod_val[..., 0] - gauss_val[..., 0]) / pair_scale,
        np.max(np.abs(kronrod_val[..., 1:] - gauss_val[..., 1:]), axis=-1)
        / lengths[rows][:, None],
    )
    rule_err = np.maximum(
        np.abs(single_rule - kronrod_val[..., 0]) / pair_scale,
        np.max(np.abs(double_rule - kronrod_val[..., 1:]), axis=-1)
        / lengths[rows][:, None],
    )
    estimates = np.where(regular_block, rule_err + ref_err, 0.0)
    promote = regular_block & ~(estimates <= tolerance)
    accepted = regular_block & ~promote
    return single_rule, double_rule, accepted, promote


def _select_cross_block_rows(
    n_total: int,
    order: int,
    max_workspace_bytes: int,
    /,
) -> int:
    rows_per_block = n_total
    while rows_per_block > 1 and (
        sweep_workspace_bytes(n_total, rows_per_block, order) > max_workspace_bytes
    ):
        rows_per_block = (rows_per_block + 1) // 2
    if sweep_workspace_bytes(n_total, rows_per_block, order) > max_workspace_bytes:
        raise ValueError(
            "[preparation-bytes] Multi-polygon cross-component certification "
            "exceeds policy.max_preparation_workspace_bytes."
        )
    return rows_per_block


def _apply_certified_near_pairs_2d(
    geometry: PanelGeometry2D,
    panel_verts: np.ndarray,
    near_pairs_list: list[np.ndarray],
    policy: ScalarLaplaceGalerkinPolicy2D,
    v_mat: np.ndarray,
    k_mat: np.ndarray,
    /,
) -> None:
    if not near_pairs_list:
        return
    near_pairs = np.concatenate(near_pairs_list, axis=0).astype(np.int64)
    if near_pairs.shape[0] > policy.max_exception_pairs:
        raise ValueError(
            "[exception-capacity] Multi-polygon cross-component near/promoted pairs "
            f"({near_pairs.shape[0]}) exceed policy.max_exception_pairs "
            f"({policy.max_exception_pairs})."
        )
    near_t = near_pairs[:, 0]
    near_s = near_pairs[:, 1]
    pairs = near_pair_values(
        geometry,
        near_t,
        near_s,
        tolerance=policy.tolerance,
        max_depth=policy.max_depth,
        max_intervals=policy.max_adaptive_intervals,
        max_workspace_bytes=policy.max_preparation_workspace_bytes,
    )
    max_single_err = float(np.max(pairs.single_errors, initial=0.0))
    max_double_err = float(np.max(pairs.double_errors, initial=0.0))
    if (
        not math.isfinite(max_single_err)
        or not math.isfinite(max_double_err)
        or max_single_err > policy.tolerance
        or max_double_err > policy.tolerance
    ):
        raise ValueError(
            "Multi-polygon cross-component quadrature failed certification: "
            f"single_error={max_single_err:.3e}, double_error={max_double_err:.3e}, "
            f"tolerance={policy.tolerance:.3e}."
        )
    v_mat[near_t, near_s] = pairs.single
    np.add.at(k_mat, (near_t, panel_verts[near_s, 0]), pairs.double[:, 0])
    np.add.at(k_mat, (near_t, panel_verts[near_s, 1]), pairs.double[:, 1])


def _assemble_cross_component_blocks_2d(
    geometry: PanelGeometry2D,
    panel_verts: np.ndarray,
    offsets: Sequence[tuple[int, int]],
    policy: ScalarLaplaceGalerkinPolicy2D,
    v_mat: np.ndarray,
    k_mat: np.ndarray,
    /,
) -> None:
    n_total = geometry.lengths.shape[0]
    cross_mask = np.ones((n_total, n_total), dtype=np.bool_)
    for start, stop in offsets:
        cross_mask[start:stop, start:stop] = False
    if not np.any(cross_mask):
        return

    order = policy.regular_order
    rows_per_block = _select_cross_block_rows(
        n_total, order, policy.max_preparation_workspace_bytes
    )
    ends = geometry.starts + geometry.lengths[:, None] * geometry.tangents
    rule = regular_panel_rule(geometry, order)
    kronrod_rule = _unit_kronrod_rule_2d()
    near_pairs_list: list[np.ndarray] = []

    for first in range(0, n_total, rows_per_block):
        rows = np.arange(first, min(first + rows_per_block, n_total), dtype=np.int64)
        cross_block = cross_mask[rows]
        if not np.any(cross_block):
            continue
        distances = segment_distances(
            geometry.starts[rows][:, None, :],
            ends[rows][:, None, :],
            geometry.starts[None, :, :],
            ends[None, :, :],
        )
        scale = np.maximum(geometry.lengths[rows][:, None], geometry.lengths[None, :])
        near_block = cross_block & (distances < policy.near_ratio * scale)
        regular_block = cross_block & ~near_block

        if np.any(regular_block):
            single_rule, double_rule, accepted, promote = (
                _eval_and_certify_cross_regular_block_2d(
                    geometry, rule, kronrod_rule, rows, regular_block, policy.tolerance
                )
            )
            acc_r, acc_s = np.nonzero(accepted)
            if acc_r.size > 0:
                acc_t = rows[acc_r]
                v_mat[acc_t, acc_s] = single_rule[acc_r, acc_s]
                np.add.at(
                    k_mat, (acc_t, panel_verts[acc_s, 0]), double_rule[acc_r, acc_s, 0]
                )
                np.add.at(
                    k_mat, (acc_t, panel_verts[acc_s, 1]), double_rule[acc_r, acc_s, 1]
                )
            near_block = near_block | promote

        near_r, near_s = np.nonzero(near_block)
        if near_r.size > 0:
            near_pairs_list.append(np.stack((rows[near_r], near_s), axis=1))

    _apply_certified_near_pairs_2d(
        geometry, panel_verts, near_pairs_list, policy, v_mat, k_mat
    )


def _subdivide_triangles_and_bary(
    tris: np.ndarray,
    bary: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-subdivide a batch of ``(K, 3, 3)`` triangles and parent barycentrics."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)
    child_tris = np.concatenate(
        (
            np.stack((v0, m01, m20), axis=1),
            np.stack((m01, v1, m12), axis=1),
            np.stack((m20, m12, v2), axis=1),
            np.stack((m01, m12, m20), axis=1),
        ),
        axis=0,
    )
    b0, b1, b2 = bary[:, 0], bary[:, 1], bary[:, 2]
    bm01 = 0.5 * (b0 + b1)
    bm12 = 0.5 * (b1 + b2)
    bm20 = 0.5 * (b2 + b0)
    child_bary = np.concatenate(
        (
            np.stack((b0, bm01, bm20), axis=1),
            np.stack((bm01, b1, bm12), axis=1),
            np.stack((bm20, bm12, b2), axis=1),
            np.stack((bm01, bm12, bm20), axis=1),
        ),
        axis=0,
    )
    return child_tris, child_bary


def _eval_newton_3d_batch(
    tris: np.ndarray,
    bary: np.ndarray,
    normals: np.ndarray,
    pts: np.ndarray,
    kappa: float,
    pts_ref: np.ndarray,
    wts_ref: np.ndarray,
    bary_ref: np.ndarray,
    include_row2: bool,
    /,
) -> tuple[np.ndarray, np.ndarray | None]:
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    jac = np.linalg.norm(np.cross(e1, e2), axis=1)
    xp = (
        tris[:, None, 0, :]
        + pts_ref[None, :, 0:1] * e1[:, None, :]
        + pts_ref[None, :, 1:2] * e2[:, None, :]
    )
    wp = jac[:, None] * wts_ref[None, :]
    diff = xp - pts[:, None, :]
    radius = np.linalg.norm(diff, axis=-1)
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
        raise ValueError(
            "3D Newton potential encountered a singular point on the boundary."
        )
    if kappa == 0.0:
        g0 = 1.0 / (4.0 * np.pi * radius)
        val0 = np.sum(wp * g0, axis=1)
        if not include_row2:
            return val0, None
        g1 = np.sum(diff * normals[:, None, :], axis=-1) / (4.0 * np.pi * radius**3)
    else:
        scaled = kappa * radius
        exp_term = np.exp(-scaled)
        g0 = exp_term / (4.0 * np.pi * radius)
        val0 = np.sum(wp * g0, axis=1)
        if not include_row2:
            return val0, None
        g1 = (
            exp_term
            * (1.0 + scaled)
            * np.sum(diff * normals[:, None, :], axis=-1)
            / (4.0 * np.pi * radius**3)
        )
    parent_bary = ein.contract("qr,krb->kqb", bary_ref, bary)
    val1 = ein.contract("kq,kqb->kb", wp * g1, parent_bary)
    return val0, val1


def _triangle_diameters_and_bbox_dists(
    tris: np.ndarray,
    pts: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    d01 = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
    d12 = np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
    d20 = np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
    diam = np.maximum(np.maximum(d01, d12), d20)
    bmin = np.min(tris, axis=1)
    bmax = np.max(tris, axis=1)
    gap = np.maximum(np.maximum(bmin - pts, pts - bmax), 0.0)
    dist = np.linalg.norm(gap, axis=1)
    return diam, dist


def _scatter_newton_3d_contributions(
    w_n0: np.ndarray,
    w_n1: np.ndarray | None,
    faces: np.ndarray,
    done_f: np.ndarray,
    done_v: np.ndarray,
    val0: np.ndarray,
    val1: np.ndarray | None,
    volume_weights: np.ndarray,
    /,
) -> None:
    np.add.at(w_n0, (done_f, done_v), val0 * volume_weights[done_v])
    if w_n1 is not None and val1 is not None:
        done_vert_tri = faces[done_f]
        weighted_val1 = val1 * volume_weights[done_v, None]
        for loc in range(3):
            np.add.at(w_n1, (done_vert_tri[:, loc], done_v), weighted_val1[:, loc])


def _certify_terminal_near_3d_pairs(
    tris: np.ndarray,
    bary: np.ndarray,
    normals: np.ndarray,
    pts: np.ndarray,
    kappa: float,
    order: int,
    val0_lo: np.ndarray,
    val1_lo: np.ndarray | None,
    include_row2: bool,
    /,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Verify unresolved max-depth near pairs via an embedded ``order + 2`` rule."""
    pts_hi, wts_hi = _regular_rule(order + 2)
    bary_hi = np.stack(
        (1.0 - pts_hi[:, 0] - pts_hi[:, 1], pts_hi[:, 0], pts_hi[:, 1]),
        axis=1,
    )
    val0_hi, val1_hi = _eval_newton_3d_batch(
        tris, bary, normals, pts, kappa, pts_hi, wts_hi, bary_hi, include_row2
    )
    err0 = np.abs(val0_hi - val0_lo) / np.maximum(np.abs(val0_hi), 1.0)
    max_err = float(np.max(err0, initial=0.0))
    if val1_hi is not None and val1_lo is not None:
        err1 = np.abs(val1_hi - val1_lo) / np.maximum(np.abs(val1_hi), 1.0)
        max_err = max(max_err, float(np.max(err1, initial=0.0)))
    if not math.isfinite(max_err) or max_err > _NEWTON_3D_NEAR_TOL:
        raise ValueError(
            "3D Newton potential adaptive subdivision reached max depth "
            f"{_NEWTON_3D_MAX_DEPTH} with uncertified near-boundary pairs "
            f"(embedded order-difference error={max_err:.3e} > {_NEWTON_3D_NEAR_TOL:.1e})."
        )
    return val0_hi, val1_hi


def _accumulate_newton_3d_chunk(
    triangles: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    volume_coords: np.ndarray,
    volume_weights: np.ndarray,
    vol_indices: np.ndarray,
    w_n0: np.ndarray,
    w_n1: np.ndarray | None,
    *,
    kappa: float,
    order: int,
    pts_ref: np.ndarray,
    wts_ref: np.ndarray,
    bary_ref: np.ndarray,
    include_row2: bool,
) -> None:
    n_faces = faces.shape[0]
    n_chunk = vol_indices.shape[0]
    active_faces = np.repeat(np.arange(n_faces, dtype=np.int64), n_chunk)
    active_vols = np.tile(vol_indices, n_faces)
    active_tris = triangles[active_faces]
    active_bary = np.broadcast_to(
        np.eye(3, dtype=np.float64)[None, :, :], (active_faces.shape[0], 3, 3)
    ).copy()

    for depth in range(_NEWTON_3D_MAX_DEPTH + 1):
        if active_faces.size == 0:
            return
        active_pts = volume_coords[active_vols]
        diam, dist = _triangle_diameters_and_bbox_dists(active_tris, active_pts)
        well_separated = dist >= _NEWTON_3D_NEAR_RATIO * diam
        if np.any(well_separated):
            val0, val1 = _eval_newton_3d_batch(
                active_tris[well_separated],
                active_bary[well_separated],
                normals[active_faces[well_separated]],
                active_pts[well_separated],
                kappa,
                pts_ref,
                wts_ref,
                bary_ref,
                include_row2,
            )
            _scatter_newton_3d_contributions(
                w_n0,
                w_n1,
                faces,
                active_faces[well_separated],
                active_vols[well_separated],
                val0,
                val1,
                volume_weights,
            )
        refine = ~well_separated
        if not np.any(refine):
            return
        if depth == _NEWTON_3D_MAX_DEPTH:
            val0_lo, val1_lo = _eval_newton_3d_batch(
                active_tris[refine],
                active_bary[refine],
                normals[active_faces[refine]],
                active_pts[refine],
                kappa,
                pts_ref,
                wts_ref,
                bary_ref,
                include_row2,
            )
            val0_hi, val1_hi = _certify_terminal_near_3d_pairs(
                active_tris[refine],
                active_bary[refine],
                normals[active_faces[refine]],
                active_pts[refine],
                kappa,
                order,
                val0_lo,
                val1_lo,
                include_row2,
            )
            _scatter_newton_3d_contributions(
                w_n0,
                w_n1,
                faces,
                active_faces[refine],
                active_vols[refine],
                val0_hi,
                val1_hi,
                volume_weights,
            )
            return
        next_count = int(np.count_nonzero(refine)) * 4
        if next_count > _NEWTON_3D_MAX_ACTIVE:
            raise ValueError(
                "3D Newton potential adaptive subdivision exceeded active triangle budget "
                f"({next_count} > {_NEWTON_3D_MAX_ACTIVE}); volume points may lie too close "
                "to the boundary."
            )
        active_tris, active_bary = _subdivide_triangles_and_bary(
            active_tris[refine], active_bary[refine]
        )
        active_faces = np.tile(active_faces[refine], 4)
        active_vols = np.tile(active_vols[refine], 4)


def _newton_potential_3d(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    volume_coords: np.ndarray,
    volume_weights: np.ndarray,
    *,
    kappa: float,
    order: int,
    include_row2: bool,
) -> np.ndarray:
    """Chunked, certified adaptive triangle-subdivision Galerkin Newton potential in 3D."""
    n_faces = faces.shape[0]
    n_verts = vertices.shape[0]
    n_vol = volume_coords.shape[0]
    pts_ref, wts_ref = _regular_rule(order)
    bary_ref = np.stack(
        (1.0 - pts_ref[:, 0] - pts_ref[:, 1], pts_ref[:, 0], pts_ref[:, 1]),
        axis=1,
    )
    triangles = vertices[faces]
    w_n0 = np.zeros((n_faces, n_vol), dtype=np.float64)
    w_n1 = np.zeros((n_verts, n_vol), dtype=np.float64) if include_row2 else None

    for start in range(0, n_vol, _NEWTON_3D_CHUNK):
        stop = min(start + _NEWTON_3D_CHUNK, n_vol)
        vol_indices = np.arange(start, stop, dtype=np.int64)
        _accumulate_newton_3d_chunk(
            triangles,
            faces,
            normals,
            volume_coords,
            volume_weights,
            vol_indices,
            w_n0,
            w_n1,
            kappa=kappa,
            order=order,
            pts_ref=pts_ref,
            wts_ref=wts_ref,
            bary_ref=bary_ref,
            include_row2=include_row2,
        )

    result = w_n0 if w_n1 is None else np.concatenate((w_n0, w_n1), axis=0)
    if not np.all(np.isfinite(result)):
        raise ValueError("3D Newton potential assembly produced non-finite entries.")
    return result


def _panel_quad_rule_3d(
    vertices: np.ndarray,
    faces: np.ndarray,
    order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    pts_ref, wts_ref = _regular_rule(order)
    triangles = vertices[faces]
    e1 = triangles[:, 1] - triangles[:, 0]
    e2 = triangles[:, 2] - triangles[:, 0]
    mapped = (
        triangles[:, None, 0, :]
        + pts_ref[None, :, 0:1] * e1[:, None, :]
        + pts_ref[None, :, 1:2] * e2[:, None, :]
    )
    # Reference triangle area is 0.5, so 2 * wts_ref sums to 1.0 on every face.
    normalized = np.broadcast_to(
        (2.0 * wts_ref)[None, :], (faces.shape[0], pts_ref.shape[0])
    ).copy()
    return mapped, normalized


def _materialize_operator_columns(
    op: AbstractLinearOperator,
    mat_policy: MaterializationPolicy,
    /,
) -> np.ndarray:
    """Assemble a dense matrix from ``op.mv`` under ``mat_policy`` in bounded chunks."""
    rows = op.target.size
    cols = op.source.size
    itemsize = np.dtype(np.float64).itemsize
    mat_policy.require(rows * cols, np.float64)
    bytes_per_col = max(rows + cols, 1) * itemsize
    mat_policy.require_workspace(bytes_per_col)
    chunk = max(
        1,
        min(
            cols,
            _MATERIALIZE_COL_CHUNK,
            mat_policy.max_workspace_bytes // max(bytes_per_col * 4, 1),
        ),
    )

    def _eval_col(col_idx: Array) -> Array:
        unit = (
            jnp.zeros((cols,), dtype=jnp.float64)
            .at[col_idx]
            .set(jnp.asarray(1.0, dtype=jnp.float64))
        )
        return op.mv(unit)

    cols_out = jax.lax.map(_eval_col, jnp.arange(cols, dtype=jnp.int32), batch_size=chunk)
    return np.asarray(cols_out.T, dtype=np.float64)


def _assemble_surface_mesh_3d(
    plan: CalderonGlobalRelationPlan, /
) -> _AssembledCalderonSystem:
    calderon = plan.calderon_3d
    if calderon is None:
        raise RuntimeError("surface-mesh-3d plan lost its ScalarCalderonGalerkin3D.")
    n_dir = calderon.spaces.vertex_count
    n_neu = calderon.spaces.face_count
    vertices = np.asarray(calderon.spaces.vertices, dtype=np.float64)
    faces = np.asarray(calderon.spaces.faces, dtype=np.int32)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)

    mat_policy = _dense_policy(max(n_dir, n_neu), max(n_dir, n_neu))
    m_mat = np.asarray(calderon.spaces.cross_mass, dtype=np.float64)
    k_mat = np.asarray(
        materialize(calderon.double_layer_weak, mat_policy), dtype=np.float64
    )
    v_mat = _materialize_operator_columns(calderon.single_layer_weak, mat_policy)
    a0_row1 = 0.5 * m_mat + k_mat
    a1_row1 = -v_mat

    if plan.include_adjoint_double_layer:
        w_mat = _materialize_operator_columns(calderon.hypersingular_weak, mat_policy)
        kp_mat = np.asarray(
            materialize(calderon.adjoint_double_layer_weak, mat_policy),
            dtype=np.float64,
        )
        a0 = np.concatenate((a0_row1, w_mat), axis=0)
        a1 = np.concatenate((a1_row1, kp_mat - 0.5 * m_mat.T), axis=0)
    else:
        a0 = a0_row1
        a1 = a1_row1

    vol_coords = np.asarray(plan.volume_coords, dtype=np.float64)
    vol_weights = np.asarray(plan.volume_weights, dtype=np.float64)
    w_newton = _newton_potential_3d(
        vertices,
        faces,
        normals,
        vol_coords,
        vol_weights,
        kappa=plan.kernel_parameter,
        order=plan.newton_quadrature_order,
        include_row2=plan.include_adjoint_double_layer,
    )
    quad_pts, quad_wts = _panel_quad_rule_3d(vertices, faces, plan.trace_quadrature_order)
    const_scale = max(float(np.linalg.norm(0.5 * m_mat @ np.ones(n_dir))), 1.0)
    return _AssembledCalderonSystem(
        a0=a0,
        a1=a1,
        w_newton=w_newton,
        vertices=vertices,
        panel_normals=normals,
        panel_quad_points=quad_pts,
        panel_quad_weights=quad_wts,
        const_scale=const_scale,
        kernel_sigma=plan.kernel_parameter * plan.kernel_parameter,
    )


def _assemble_calderon_system(
    plan: CalderonGlobalRelationPlan, /
) -> _AssembledCalderonSystem:
    match plan.geometry_kind:
        case "polygon-2d":
            return _assemble_polygon_2d(plan)
        case "multi-polygon-2d":
            return _assemble_multi_polygon_2d(plan)
        case "surface-mesh-3d":
            return _assemble_surface_mesh_3d(plan)
        case invalid:
            assert_never(invalid)


# ---------------------------------------------------------------------------
# Lift Coupling & JAX-Traceable RHS Evaluator
# ---------------------------------------------------------------------------


def _panel_average_neumann_basis(
    lift: AbstractAffineTraceLift,
    quad_points: Array,
    panel_normals: Array,
    quad_weights: Array,
    /,
) -> Array:
    """Compute DP0 panel-averaged Neumann traces ``E_1`` of ``lift.basis``."""
    n_panels, n_quad, dim = quad_points.shape
    normals_rep = jnp.broadcast_to(panel_normals[:, None, :], (n_panels, n_quad, dim))
    traces = lift.basis_traces(quad_points, normals_rep, ("neumann",))["neumann"]
    return ein.contract("pqm,pq->pm", traces.astype(jnp.float64), quad_weights)


def _panel_average_neumann_particular(
    lift: AbstractAffineTraceLift,
    quad_points: Array,
    panel_normals: Array,
    quad_weights: Array,
    boundary_data: Mapping[str, Any],
    /,
) -> Array:
    """Compute DP0 panel-averaged Neumann traces of ``lift.particular``."""
    n_panels, n_quad, dim = quad_points.shape
    normals_rep = jnp.broadcast_to(panel_normals[:, None, :], (n_panels, n_quad, dim))
    traces = lift.particular_traces(
        quad_points, normals_rep, boundary_data, ("neumann",)
    )["neumann"]
    return ein.contract("pq,pq->p", traces.astype(jnp.float64), quad_weights)


def _assemble_lift_and_aux_operators(
    assembled: _AssembledCalderonSystem,
    partition: CalderonBoundaryPartition,
    lift: AbstractAffineTraceLift,
    /,
) -> tuple[Array, Array]:
    p = assembled.a0.shape[0]
    m = lift.num_unknowns
    a0_j = jnp.asarray(assembled.a0, dtype=jnp.float64)
    a1_j = jnp.asarray(assembled.a1, dtype=jnp.float64)
    b_mat = jnp.zeros((p, m), dtype=jnp.float64)

    if m > 0 and partition.unknown_encoded_dirichlet:
        enc_d = jnp.asarray(partition.unknown_encoded_dirichlet, dtype=jnp.int32)
        verts_enc = jnp.asarray(
            assembled.vertices[list(partition.unknown_encoded_dirichlet)],
            dtype=jnp.float64,
        )
        e0_enc = lift.basis(verts_enc).astype(jnp.float64)
        b_mat = b_mat + a0_j[:, enc_d] @ e0_enc

    if m > 0 and partition.unknown_encoded_neumann:
        enc_n = jnp.asarray(partition.unknown_encoded_neumann, dtype=jnp.int32)
        idx_list = list(partition.unknown_encoded_neumann)
        q_pts = jnp.asarray(assembled.panel_quad_points[idx_list], dtype=jnp.float64)
        q_nrm = jnp.asarray(assembled.panel_normals[idx_list], dtype=jnp.float64)
        q_wts = jnp.asarray(assembled.panel_quad_weights[idx_list], dtype=jnp.float64)
        e1_enc = _panel_average_neumann_basis(lift, q_pts, q_nrm, q_wts)
        b_mat = b_mat + a1_j[:, enc_n] @ e1_enc

    aux_blocks: list[Array] = []
    if partition.unknown_auxiliary_dirichlet:
        aux_d = jnp.asarray(partition.unknown_auxiliary_dirichlet, dtype=jnp.int32)
        aux_blocks.append(a0_j[:, aux_d])
    if partition.unknown_auxiliary_neumann:
        aux_n = jnp.asarray(partition.unknown_auxiliary_neumann, dtype=jnp.int32)
        aux_blocks.append(a1_j[:, aux_n])
    b_prime = (
        jnp.concatenate(aux_blocks, axis=1)
        if aux_blocks
        else jnp.zeros((p, 0), dtype=jnp.float64)
    )
    return b_mat, b_prime


def _lookup_first_present(
    boundary_data: Mapping[str, Any],
    keys: tuple[str, ...],
    /,
) -> tuple[bool, Any]:
    for key in keys:
        if key in boundary_data and boundary_data[key] is not None:
            return True, boundary_data[key]
    return False, None


def _coerce_prescribed_array(
    spec: Any,
    subset_indices: Array,
    total_dofs: int,
    label: str,
    /,
) -> Array:
    arr = jnp.asarray(spec, dtype=jnp.float64)
    k = subset_indices.shape[0]
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (k,))
    if arr.shape == (k,):
        return arr
    if arr.shape == (k, 1):
        return arr[:, 0]
    if arr.shape == (total_dofs,):
        return arr[subset_indices]
    if arr.shape == (total_dofs, 1):
        return arr[subset_indices, 0]
    raise ValueError(
        f"Prescribed {label} data must have shape ({k},), ({total_dofs},), or (); "
        f"got {arr.shape}."
    )


def _eval_callable_dirichlet(spec: Callable[..., Any], coords: Array, /) -> Array:
    raw = jnp.asarray(spec(coords), dtype=jnp.float64)
    k = coords.shape[0]
    if raw.ndim == 0:
        return jnp.broadcast_to(raw, (k,))
    if raw.shape == (k,):
        return raw
    if raw.shape == (k, 1):
        return raw[:, 0]
    raise ValueError(
        f"Prescribed dirichlet callable returned shape {raw.shape}; expected ({k},)."
    )


def _eval_callable_neumann(
    spec: Callable[..., Any],
    quad_points: Array,
    panel_normals: Array,
    quad_weights: Array,
    /,
) -> Array:
    k, n_quad, dim = quad_points.shape
    flat_pts = quad_points.reshape((k * n_quad, dim))
    flat_nrm = jnp.broadcast_to(panel_normals[:, None, :], (k, n_quad, dim)).reshape(
        (k * n_quad, dim)
    )
    arity = _positional_arity(spec)
    raw = jnp.asarray(
        spec(flat_pts) if arity == 1 else spec(flat_pts, flat_nrm),
        dtype=jnp.float64,
    )
    if raw.ndim == 0:
        samples = jnp.broadcast_to(raw, (k, n_quad))
    elif raw.shape == (k * n_quad,):
        samples = raw.reshape((k, n_quad))
    elif raw.shape == (k * n_quad, 1):
        samples = raw[:, 0].reshape((k, n_quad))
    else:
        raise ValueError(
            f"Prescribed neumann callable returned shape {raw.shape}; "
            f"expected ({k * n_quad},)."
        )
    return ein.contract("pq,pq->p", samples, quad_weights)


@final
class _DirichletRhsBlock(StrictModule, NonTrainableState):
    """Dynamic PyTree block for prescribed or encoded Dirichlet RHS contributions."""

    matrix: Array
    vertices: Array
    indices: Array | None
    total_dofs: int = eqx.field(static=True)
    is_prescribed: bool = eqx.field(static=True)

    def contribution(
        self, lift: AbstractAffineTraceLift, boundary_data: Mapping[str, Any], /
    ) -> Array:
        if self.is_prescribed and self.indices is not None:
            found_d, spec_d = _lookup_first_present(
                boundary_data, ("prescribed_dirichlet", "dirichlet", "dirichlet_fn")
            )
            if found_d:
                vals = (
                    _eval_callable_dirichlet(spec_d, self.vertices)
                    if callable(spec_d)
                    else _coerce_prescribed_array(
                        spec_d, self.indices, self.total_dofs, "dirichlet"
                    )
                )
            else:
                vals = lift.particular(self.vertices, boundary_data).astype(jnp.float64)
        else:
            vals = lift.particular(self.vertices, boundary_data).astype(jnp.float64)
        return self.matrix @ vals


@final
class _NeumannRhsBlock(StrictModule, NonTrainableState):
    """Dynamic PyTree block for prescribed or encoded Neumann RHS contributions."""

    matrix: Array
    quad_points: Array
    panel_normals: Array
    quad_weights: Array
    indices: Array | None
    total_dofs: int = eqx.field(static=True)
    is_prescribed: bool = eqx.field(static=True)

    def contribution(
        self, lift: AbstractAffineTraceLift, boundary_data: Mapping[str, Any], /
    ) -> Array:
        if self.is_prescribed and self.indices is not None:
            found_n, spec_n = _lookup_first_present(
                boundary_data, ("prescribed_neumann", "neumann", "neumann_fn")
            )
            if found_n:
                vals = (
                    _eval_callable_neumann(
                        spec_n, self.quad_points, self.panel_normals, self.quad_weights
                    )
                    if callable(spec_n)
                    else _coerce_prescribed_array(
                        spec_n, self.indices, self.total_dofs, "neumann"
                    )
                )
            else:
                vals = _panel_average_neumann_particular(
                    lift,
                    self.quad_points,
                    self.panel_normals,
                    self.quad_weights,
                    boundary_data,
                )
        else:
            vals = _panel_average_neumann_particular(
                lift,
                self.quad_points,
                self.panel_normals,
                self.quad_weights,
                boundary_data,
            )
        return self.matrix @ vals


@final
class _CalderonRhsEvaluator(StrictModule, NonTrainableState):
    """Callable PyTree module evaluating Calderón RHS without closure-hidden arrays."""

    lift: AbstractAffineTraceLift
    dirichlet_blocks: tuple[_DirichletRhsBlock, ...]
    neumann_blocks: tuple[_NeumannRhsBlock, ...]
    num_equations: int = eqx.field(static=True)

    def __call__(self, boundary_data: Mapping[str, Any], /) -> Array:
        rhs = jnp.zeros((self.num_equations,), dtype=jnp.float64)
        for d_block in self.dirichlet_blocks:
            rhs = rhs - d_block.contribution(self.lift, boundary_data)
        for n_block in self.neumann_blocks:
            rhs = rhs - n_block.contribution(self.lift, boundary_data)
        return rhs


def _make_dirichlet_rhs_block(
    assembled: _AssembledCalderonSystem,
    indices: tuple[int, ...],
    total_dofs: int,
    *,
    is_prescribed: bool,
) -> _DirichletRhsBlock:
    idx_list = list(indices)
    return _DirichletRhsBlock(
        matrix=jnp.asarray(assembled.a0[:, idx_list], dtype=jnp.float64),
        vertices=jnp.asarray(assembled.vertices[idx_list], dtype=jnp.float64),
        indices=jnp.asarray(idx_list, dtype=jnp.int32) if is_prescribed else None,
        total_dofs=total_dofs,
        is_prescribed=is_prescribed,
    )


def _make_neumann_rhs_block(
    assembled: _AssembledCalderonSystem,
    indices: tuple[int, ...],
    total_dofs: int,
    *,
    is_prescribed: bool,
) -> _NeumannRhsBlock:
    idx_list = list(indices)
    return _NeumannRhsBlock(
        matrix=jnp.asarray(assembled.a1[:, idx_list], dtype=jnp.float64),
        quad_points=jnp.asarray(assembled.panel_quad_points[idx_list], dtype=jnp.float64),
        panel_normals=jnp.asarray(assembled.panel_normals[idx_list], dtype=jnp.float64),
        quad_weights=jnp.asarray(
            assembled.panel_quad_weights[idx_list], dtype=jnp.float64
        ),
        indices=jnp.asarray(idx_list, dtype=jnp.int32) if is_prescribed else None,
        total_dofs=total_dofs,
        is_prescribed=is_prescribed,
    )


def _build_calderon_rhs_evaluator(
    assembled: _AssembledCalderonSystem,
    partition: CalderonBoundaryPartition,
    lift: AbstractAffineTraceLift,
    /,
) -> RhsEvaluator:
    """Build deterministic, JAX-traceable ``f(d)`` PyTree evaluator for Calderón."""
    d_blocks: list[_DirichletRhsBlock] = []
    if partition.prescribed_dirichlet:
        d_blocks.append(
            _make_dirichlet_rhs_block(
                assembled,
                partition.prescribed_dirichlet,
                partition.num_dirichlet_dofs,
                is_prescribed=True,
            )
        )
    if partition.unknown_encoded_dirichlet:
        d_blocks.append(
            _make_dirichlet_rhs_block(
                assembled,
                partition.unknown_encoded_dirichlet,
                partition.num_dirichlet_dofs,
                is_prescribed=False,
            )
        )
    n_blocks: list[_NeumannRhsBlock] = []
    if partition.prescribed_neumann:
        n_blocks.append(
            _make_neumann_rhs_block(
                assembled,
                partition.prescribed_neumann,
                partition.num_neumann_dofs,
                is_prescribed=True,
            )
        )
    if partition.unknown_encoded_neumann:
        n_blocks.append(
            _make_neumann_rhs_block(
                assembled,
                partition.unknown_encoded_neumann,
                partition.num_neumann_dofs,
                is_prescribed=False,
            )
        )
    return _CalderonRhsEvaluator(
        lift=lift,
        dirichlet_blocks=tuple(d_blocks),
        neumann_blocks=tuple(n_blocks),
        num_equations=assembled.a0.shape[0],
    )


def _compute_calderon_gate_defect(
    assembled: _AssembledCalderonSystem,
    partition: CalderonBoundaryPartition,
    lift: AbstractAffineTraceLift,
    /,
) -> float:
    """Measure max ``|beta|`` on prescribed/encoded Dirichlet and ``|beta|, |dn_beta|`` on prescribed/encoded Neumann DOFs."""
    max_defect = 0.0
    dir_indices = list(partition.prescribed_dirichlet) + list(
        partition.unknown_encoded_dirichlet
    )
    if dir_indices:
        verts_d = jnp.asarray(
            assembled.vertices[dir_indices],
            dtype=jnp.float64,
        )
        gate_d = np.asarray(lift.gate(verts_d), dtype=np.float64)
        if not np.all(np.isfinite(gate_d)):
            raise ValueError(
                "Lift gate produced non-finite values on prescribed/encoded Dirichlet "
                "vertices."
            )
        max_defect = max(max_defect, float(np.max(np.abs(gate_d), initial=0.0)))

    neu_indices = list(partition.prescribed_neumann) + list(
        partition.unknown_encoded_neumann
    )
    if neu_indices:
        q_pts = jnp.asarray(assembled.panel_quad_points[neu_indices], dtype=jnp.float64)
        q_nrm = jnp.asarray(assembled.panel_normals[neu_indices], dtype=jnp.float64)
        n_panels, n_quad, dim = q_pts.shape
        flat_pts = q_pts.reshape((n_panels * n_quad, dim))
        flat_nrm = jnp.broadcast_to(q_nrm[:, None, :], (n_panels, n_quad, dim)).reshape(
            (n_panels * n_quad, dim)
        )
        gate_n = np.asarray(lift.gate(flat_pts), dtype=np.float64)
        grad_gate = jax.vmap(jax.grad(lambda pt: lift.gate(pt).reshape(())))(flat_pts)
        dn_gate = np.asarray(jnp.sum(grad_gate * flat_nrm, axis=-1), dtype=np.float64)
        if not np.all(np.isfinite(gate_n)) or not np.all(np.isfinite(dn_gate)):
            raise ValueError(
                "Lift gate or normal derivative produced non-finite values on "
                "prescribed/encoded Neumann panels."
            )
        max_defect = max(
            max_defect,
            float(np.max(np.abs(gate_n), initial=0.0)),
            float(np.max(np.abs(dn_gate), initial=0.0)),
        )
    return max_defect


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


@checked
def prepare_calderon_global_relation(
    plan: CalderonGlobalRelationPlan,
    /,
) -> PreparedGlobalRelation:
    """Assemble and certify a ``PreparedGlobalRelation`` from a Calderón BEM plan."""
    assembled = _assemble_calderon_system(plan)
    if plan.verify_gate:
        gate_defect = _compute_calderon_gate_defect(assembled, plan.partition, plan.lift)
        if gate_defect > _CALDERON_GATE_TOLERANCE:
            raise ValueError(
                "Lift gate does not vanish on prescribed/encoded Calderón boundary DOFs "
                f"(max gate defect={gate_defect:.3e} > {_CALDERON_GATE_TOLERANCE:.1e}). "
                "Supply a geometry-conforming gate-vanishing lift, or set "
                "verify_gate=False explicitly when the interior residual v == 0."
            )
    b_mat, b_prime = _assemble_lift_and_aux_operators(
        assembled, plan.partition, plan.lift
    )
    rhs_eval = _build_calderon_rhs_evaluator(assembled, plan.partition, plan.lift)
    return PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        B_prime=b_prime,
        volume_coords=plan.volume_coords,
        volume_test_weights=assembled.w_newton,
        lift=plan.lift,
        rhs_evaluator=rhs_eval,
        rule=plan.rule,
        is_linear=plan.is_linear,
        annihilator_rcond=plan.annihilator_rcond,
        max_unknowns=plan.max_boundary_dofs,
        max_tests=plan.max_boundary_dofs,
        plan_id=plan.plan_id,
    )


@checked
def audit_calderon_bridge(
    plan: CalderonGlobalRelationPlan,
    /,
    *,
    tolerance: float = 1e-3,
) -> CalderonBridgeEvidence:
    """Audit Calderón boundary and Newton-potential identities on exact fields.

    Tests the assembled operators on the constant field ``u_0(x) = 1`` and a
    non-degenerate linear field ``u_1(x) = c · x`` (exact in P1 Dirichlet and
    DP0 Neumann trace spaces with zero trace-projection error), pairing each
    with ``q = -sigma u`` so both Laplace (``sigma = 0``) and modified
    Helmholtz (``sigma = kappa^2 > 0``) identities are verified directly.
    Also audits lift gate vanishing on prescribed and encoded boundary DOFs.
    """
    tol = finite_real_scalar(tolerance, "tolerance")
    if tol < 0.0:
        raise ValueError("tolerance must be nonnegative.")

    assembled = _assemble_calderon_system(plan)
    gate_defect = _compute_calderon_gate_defect(assembled, plan.partition, plan.lift)
    gate_certified = gate_defect <= _CALDERON_GATE_TOLERANCE
    n_dir = assembled.vertices.shape[0]
    vol_coords = np.asarray(plan.volume_coords, dtype=np.float64)
    sigma = assembled.kernel_sigma

    # Constant field u_0 = 1, dn_u_0 = 0, q_0 = -sigma.
    u_const = np.ones((n_dir,), dtype=np.float64)
    res_const = assembled.a0 @ u_const
    if sigma != 0.0:
        q_const = np.full((vol_coords.shape[0],), -sigma, dtype=np.float64)
        res_const = res_const + assembled.w_newton @ q_const
    const_defect = float(np.linalg.norm(res_const)) / assembled.const_scale

    # Linear field u_1(x) = c · x, dn_u_1 = c · n, q_1 = -sigma (c · x).
    coeff = (
        np.asarray([1.0, -2.0], dtype=np.float64)
        if plan.spatial_dim == 2
        else np.asarray([1.0, -2.0, 1.5], dtype=np.float64)
    )
    u_lin = assembled.vertices @ coeff
    dn_lin = assembled.panel_normals @ coeff
    term_d = assembled.a0 @ u_lin
    term_n = assembled.a1 @ dn_lin
    res_lin = term_d + term_n
    lin_scale = float(np.linalg.norm(term_d) + np.linalg.norm(term_n))
    if sigma != 0.0:
        q_lin = -sigma * (vol_coords @ coeff)
        term_v = assembled.w_newton @ q_lin
        res_lin = res_lin + term_v
        lin_scale += float(np.linalg.norm(term_v))
    lin_defect = float(np.linalg.norm(res_lin)) / max(lin_scale, 1.0)

    certified = (
        math.isfinite(const_defect)
        and math.isfinite(lin_defect)
        and const_defect <= tol
        and lin_defect <= tol
    )
    return CalderonBridgeEvidence(
        constant_harmonic_defect=const_defect,
        linear_harmonic_defect=lin_defect,
        identity_certified=certified,
        gate_defect=gate_defect,
        gate_certified=gate_certified,
        tolerance=tol,
        boundary_dofs=plan.dirichlet_dofs + plan.neumann_dofs,
        dirichlet_dofs=plan.dirichlet_dofs,
        neumann_dofs=plan.neumann_dofs,
        panel_count=plan.panel_count,
        equation_count=assembled.a0.shape[0],
        geometry_kind=plan.geometry_kind,
        kernel_family=plan.kernel_family,
        newton_quadrature_order=plan.newton_quadrature_order,
    )


__all__ = [
    "CalderonBoundaryPartition",
    "CalderonBridgeEvidence",
    "CalderonGeometryKind",
    "CalderonGlobalRelationPlan",
    "CalderonKernelFamily",
    "audit_calderon_bridge",
    "prepare_calderon_global_relation",
]
