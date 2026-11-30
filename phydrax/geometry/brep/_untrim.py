#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified CAD untrimming into watertight all-quad multi-patch NURBS atlases.

Converts an arbitrary trimmed or untrimmed ``BRepModel`` into a conforming,
watertight multi-patch ``UntrimmedBRepAtlas`` whose patches are rational
``BSplineSurfacePatch`` surfaces over ``[0, 1]^2`` with body-outward normals
``dS/du x dS/dv`` and a shared homogeneous control-point pool ``(w*x, w*y, w*z, w)``
deduplicated strictly by exact topological identity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from typing import final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._geometry_predicates import (
    orient2d,
    polygon_simplicity_2d,
    PolygonSimplicityStatus,
    PredicateMode,
    segment_intersections_2d,
    SegmentIntersectionStatus,
)
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...typing import checked, Dim, Float64, parse
from .._atlas import BoundaryAtlas
from ._boolean_core import AffinePCurve, PeriodicPCurve
from ._bspline_embedding import certify_surface_regularity
from ._bspline_ops import (
    eval_surface_patch_host,
    eval_surface_patch_jacobian_host,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._constructors import _Builder, assemble_brep_model
from ._loft import (
    _elevate_degree,
    _ExactCurve,
    _ExactSurface,
    _float_to_fraction,
    _insert_knot,
    _scale_hom_curve,
    _unify_exact_curves,
)
from ._model import BRepBoundaryMap, BRepEntityId, BRepModel
from ._nurbs_conversion import (
    _bspline_surface_to_exact_raw,
    _curve_to_exact_nurbs,
    _remap_exact_knots,
    curve_to_nurbs,
    surface_patch_to_nurbs,
)
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConicRootLinePCurve,
    EllipseCurve,
    ExactLineCurve,
    HyperbolaCurve,
    LineCurve,
    OffsetSurface,
    PlanePatch,
)
from ._placed import PlacedCurve
from ._tspline import TSplineSurfacePatch


if TYPE_CHECKING:
    from ._differentiable import _RealizedBSplineSurfacePatch


UntrimStatus: TypeAlias = Literal["certified", "exact", "refused"]
UntrimRegularizationPolicy: TypeAlias = Literal["none", "tikhonov"]
type _PCurveChain = tuple[tuple[AbstractCurve, float, float, bool], ...]


class UntrimmedPoolDim(Dim):
    """Nominal extent of deduplicated homogeneous control points in an atlas."""


class UntrimmedPatchDim(Dim):
    """Nominal extent of untrimmed NURBS patches in an atlas."""


_ZERO = Fraction(0)
_ONE = Fraction(1)
_HALF = Fraction(1, 2)
_QUARTER = Fraction(1, 4)
_THREE_QUARTERS = Fraction(3, 4)
_SMOOTH_CORNER_COS_THRESHOLD = -math.cos(math.radians(30.0))
_SHARED_POINT_TOL = 1.0e-9
_UNTRIM_POLICY_KIND = "brep-untrim-policy"


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number.")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _require_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    return int(value)


def _positive_int(value: int, name: str, /) -> int:
    scalar = _require_int(value, name)
    if scalar < 1:
        raise ValueError(f"{name} must be at least one.")
    return scalar


# ---------------------------------------------------------------------------
# Public policy, adjacency, evidence, and atlas modules


@final
class UntrimPolicy(StrictModule, NonTrainableState):
    """Policy governing CAD untrimming, collocation regularization, and certification."""

    approximation: CertifiedApproximationPolicy = eqx.field(static=True)
    regularization: UntrimRegularizationPolicy = eqx.field(static=True)
    tikhonov_lambda: float = eqx.field(static=True)
    max_edge_refinement_rounds: int = eqx.field(static=True)
    max_patches_per_face: int = eqx.field(static=True)
    enforce_regularity: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        approximation: CertifiedApproximationPolicy | None = None,
        regularization: UntrimRegularizationPolicy = "tikhonov",
        tikhonov_lambda: float = 1.0e-12,
        max_edge_refinement_rounds: int = 8,
        max_patches_per_face: int = 64,
        enforce_regularity: bool = True,
    ) -> None:
        approx = (
            CertifiedApproximationPolicy() if approximation is None else approximation
        )
        reg = parse(regularization, UntrimRegularizationPolicy, "regularization")
        lam = _nonnegative_finite_float(tikhonov_lambda, "tikhonov_lambda")
        rounds = _positive_int(max_edge_refinement_rounds, "max_edge_refinement_rounds")
        max_patches = _positive_int(max_patches_per_face, "max_patches_per_face")
        if not isinstance(enforce_regularity, bool):
            raise TypeError("enforce_regularity must be a boolean.")
        self.approximation = approx
        self.regularization = reg
        self.tikhonov_lambda = lam
        self.max_edge_refinement_rounds = rounds
        self.max_patches_per_face = max_patches
        self.enforce_regularity = enforce_regularity
        self.policy_id = canonical_fingerprint(
            {
                "kind": _UNTRIM_POLICY_KIND,
                "approximation": approx.policy_id,
                "regularization": reg,
                "tikhonov_lambda": lam,
                "max_edge_refinement_rounds": rounds,
                "max_patches_per_face": max_patches,
                "enforce_regularity": enforce_regularity,
            }
        )


@final
class UntrimmedPatchAdjacency(StrictModule, NonTrainableState):
    """Canonical topological adjacency between two conforming NURBS patch sides."""

    left_patch: int = eqx.field(static=True)
    left_side: int = eqx.field(static=True)
    right_patch: int = eqx.field(static=True)
    right_side: int = eqx.field(static=True)
    orientation_sign: int = eqx.field(static=True)
    shared_edge_index: int = eqx.field(static=True)
    dihedral_angle_rad: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        left_patch: int,
        left_side: int,
        right_patch: int,
        right_side: int,
        orientation_sign: int,
        shared_edge_index: int,
        dihedral_angle_rad: float,
    ) -> None:
        lp = _require_int(left_patch, "left_patch")
        ls = _require_int(left_side, "left_side")
        rp = _require_int(right_patch, "right_patch")
        rs = _require_int(right_side, "right_side")
        sign = _require_int(orientation_sign, "orientation_sign")
        edge_idx = _require_int(shared_edge_index, "shared_edge_index")
        angle = _nonnegative_finite_float(dihedral_angle_rad, "dihedral_angle_rad")
        if ls not in (0, 1, 2, 3) or rs not in (0, 1, 2, 3):
            raise ValueError("Patch side indices must be in {0, 1, 2, 3}.")
        if sign not in (-1, 1):
            raise ValueError("orientation_sign must be -1 or +1.")
        if lp < 0 or rp < 0:
            raise ValueError("Patch indices must be nonnegative.")
        self.left_patch = lp
        self.left_side = ls
        self.right_patch = rp
        self.right_side = rs
        self.orientation_sign = sign
        self.shared_edge_index = edge_idx
        self.dihedral_angle_rad = angle


@final
class UntrimmedBRepEvidence(StrictModule, NonTrainableState):
    """Continuous error, regularity, conditioning, and refusal diagnostics per patch."""

    __strict_contract__ = True

    position_error_bounds: Float64[UntrimmedPatchDim]
    normal_angle_bounds: Float64[UntrimmedPatchDim]
    jacobian_lower_bounds: Float64[UntrimmedPatchDim]
    collocation_condition_numbers: Float64[UntrimmedPatchDim]
    statuses: tuple[UntrimStatus, ...] = eqx.field(static=True)
    reasons: tuple[str, ...] = eqx.field(static=True)
    watertight: bool = eqx.field(static=True)
    max_position_error: float = eqx.field(static=True)
    max_normal_angle_error: float = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    atlas_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        position_error_bounds: ArrayLike,
        normal_angle_bounds: ArrayLike,
        jacobian_lower_bounds: ArrayLike,
        collocation_condition_numbers: ArrayLike,
        statuses: Sequence[UntrimStatus],
        reasons: Sequence[str],
        watertight: bool,
        max_position_error: float,
        max_normal_angle_error: float,
        model_id: str,
        atlas_id: str,
    ) -> None:
        pos = jnp.asarray(position_error_bounds, dtype=jnp.float64)
        ang = jnp.asarray(normal_angle_bounds, dtype=jnp.float64)
        jac = jnp.asarray(jacobian_lower_bounds, dtype=jnp.float64)
        cond = jnp.asarray(collocation_condition_numbers, dtype=jnp.float64)
        parsed_statuses = tuple(
            parse(status, UntrimStatus, "statuses") for status in statuses
        )
        reasons_ = tuple(str(reason) for reason in reasons)
        count = pos.shape[0] if pos.ndim == 1 else -1
        if len(parsed_statuses) != count or len(reasons_) != count:
            raise ValueError(
                "statuses and reasons must have one entry per untrimmed patch."
            )
        if not isinstance(watertight, bool):
            raise TypeError("watertight must be a boolean.")
        self.position_error_bounds = pos
        self.normal_angle_bounds = ang
        self.jacobian_lower_bounds = jac
        self.collocation_condition_numbers = cond
        self.statuses = parsed_statuses
        self.reasons = reasons_
        self.watertight = watertight
        self.max_position_error = float(max_position_error)
        self.max_normal_angle_error = float(max_normal_angle_error)
        self.model_id = str(model_id)
        self.atlas_id = str(atlas_id)

    @property
    def accepted(self) -> bool:
        """True iff every patch is certified or exact."""
        return all(status in ("exact", "certified") for status in self.statuses)


def _patch_boundary_curve_exact(patch: BSplineSurfacePatch, side: int, /) -> BSplineCurve:
    """Extract the exact 3D boundary ``BSplineCurve`` along ``side`` in {0,1,2,3}."""
    nu, nv = patch.control_points.shape[0], patch.control_points.shape[1]
    ex_pts = patch.exact_control_points
    ex_w = patch.exact_weights
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    if side == 0:
        pts_arr = ctrl[:, 0, :]
        w_arr = weights[:, 0]
        knots_arr = np.asarray(patch.u_knots, dtype=np.float64)
        deg = patch.u_degree
        ex_c = tuple(ex_pts[i][0] for i in range(nu))
        ex_wt = tuple(ex_w[i][0] for i in range(nu))
        ex_k = patch.exact_u_knots
    elif side == 1:
        pts_arr = ctrl[-1, :, :]
        w_arr = weights[-1, :]
        knots_arr = np.asarray(patch.v_knots, dtype=np.float64)
        deg = patch.v_degree
        ex_c = tuple(ex_pts[-1][j] for j in range(nv))
        ex_wt = tuple(ex_w[-1][j] for j in range(nv))
        ex_k = patch.exact_v_knots
    elif side == 2:
        pts_arr = ctrl[:, -1, :]
        w_arr = weights[:, -1]
        knots_arr = np.asarray(patch.u_knots, dtype=np.float64)
        deg = patch.u_degree
        ex_c = tuple(ex_pts[i][-1] for i in range(nu))
        ex_wt = tuple(ex_w[i][-1] for i in range(nu))
        ex_k = patch.exact_u_knots
    elif side == 3:
        pts_arr = ctrl[0, :, :]
        w_arr = weights[0, :]
        knots_arr = np.asarray(patch.v_knots, dtype=np.float64)
        deg = patch.v_degree
        ex_c = tuple(ex_pts[0][j] for j in range(nv))
        ex_wt = tuple(ex_w[0][j] for j in range(nv))
        ex_k = patch.exact_v_knots
    else:
        raise ValueError("Patch side must be in {0, 1, 2, 3}.")
    return BSplineCurve(
        pts_arr,
        w_arr,
        knots_arr,
        deg,
        exact_control_points=ex_c,
        exact_weights=ex_wt,
        exact_knots=ex_k,
    )


def _side_pool_sequence(pool_indices: np.ndarray, side: int, /) -> tuple[int, ...]:
    if side == 0:
        return tuple(int(v) for v in pool_indices[:, 0])
    if side == 1:
        return tuple(int(v) for v in pool_indices[-1, :])
    if side == 2:
        return tuple(int(v) for v in pool_indices[:, -1])
    if side == 3:
        return tuple(int(v) for v in pool_indices[0, :])
    raise ValueError("Patch side must be in {0, 1, 2, 3}.")


def _side_pcurve_and_sense(side: int, aligned: bool, /) -> tuple[ExactLineCurve, int]:
    """Return ``(pcurve, coedge_sense)`` for CCW traversal around ``[0, 1]^2``."""
    z, o = _ZERO, _ONE
    if side == 0:
        return (
            (ExactLineCurve((z, z), (o, z)), 1)
            if aligned
            else (
                ExactLineCurve((o, z), (z, z)),
                -1,
            )
        )
    if side == 1:
        return (
            (ExactLineCurve((o, z), (o, o)), 1)
            if aligned
            else (
                ExactLineCurve((o, o), (o, z)),
                -1,
            )
        )
    if side == 2:
        return (
            (ExactLineCurve((z, o), (o, o)), -1)
            if aligned
            else (
                ExactLineCurve((o, o), (z, o)),
                1,
            )
        )
    if side == 3:
        return (
            (ExactLineCurve((z, z), (z, o)), -1)
            if aligned
            else (
                ExactLineCurve((z, o), (z, z)),
                1,
            )
        )
    raise ValueError("Patch side must be in {0, 1, 2, 3}.")


def _validate_pole_vertex_groups(
    pole_vertex_groups: Sequence[Sequence[int]], pool_size: int, /
) -> tuple[tuple[int, ...], ...]:
    seen_pool_ids: set[int] = set()
    canonical_groups: list[tuple[int, ...]] = []
    for group in pole_vertex_groups:
        ids = tuple(sorted({_require_int(pid, "pole_vertex_groups") for pid in group}))
        if not ids:
            raise ValueError("Each pole_vertex_groups entry must be nonempty.")
        if ids[0] < 0 or ids[-1] >= pool_size:
            raise ValueError("pole_vertex_groups contains an out-of-range pool index.")
        if any(pid in seen_pool_ids for pid in ids):
            raise ValueError("pole_vertex_groups entries must be mutually disjoint.")
        seen_pool_ids.update(ids)
        canonical_groups.append(ids)
    canonical_groups.sort(key=lambda grp: grp[0])
    return tuple(canonical_groups)


def _validate_degenerate_sides(
    degenerate_sides: Sequence[tuple[int, int]], num_patches: int, /
) -> tuple[tuple[int, int], ...]:
    canonical: set[tuple[int, int]] = set()
    for item in degenerate_sides:
        if len(item) != 2:
            raise ValueError(
                "degenerate_sides entries must be (patch_index, side) pairs."
            )
        p_idx = _require_int(item[0], "degenerate_sides.patch_index")
        side = _require_int(item[1], "degenerate_sides.side")
        if not (0 <= p_idx < num_patches) or side not in (0, 1, 2, 3):
            raise ValueError("degenerate_sides contains an invalid (patch_index, side).")
        canonical.add((p_idx, side))
    return tuple(sorted(canonical))


def _canonicalize_brep_patches_by_pool(
    patches: Sequence[BSplineSurfacePatch],
    host_indices: Sequence[np.ndarray],
    pool_to_pole_rep: dict[int, int],
    /,
) -> tuple[BSplineSurfacePatch, ...]:
    """Unify float and exact algebraic banks across patches sharing pool entries."""
    canon_cp_f: dict[int, np.ndarray] = {}
    canon_cp_ex: dict[int, tuple[ExactScalar, ...]] = {}
    canon_w_f: dict[int, float] = {}
    canon_w_ex: dict[int, ExactScalar] = {}
    for p_idx, patch in enumerate(patches):
        idx_grid = host_indices[p_idx]
        cp_host = np.asarray(patch.control_points, dtype=np.float64)
        w_host = np.asarray(patch.weights, dtype=np.float64)
        ex_cp = patch.exact_control_points
        ex_w = patch.exact_weights
        for i in range(idx_grid.shape[0]):
            for j in range(idx_grid.shape[1]):
                pid = int(idx_grid[i, j])
                rep = pool_to_pole_rep.get(pid, pid)
                if rep not in canon_cp_ex:
                    canon_cp_f[rep] = cp_host[i, j]
                    canon_cp_ex[rep] = ex_cp[i][j]
                if pid not in canon_w_ex:
                    canon_w_f[pid] = float(w_host[i, j])
                    canon_w_ex[pid] = ex_w[i][j]
    canonical: list[BSplineSurfacePatch] = []
    for p_idx, patch in enumerate(patches):
        idx_grid = host_indices[p_idx]
        nu, nv = idx_grid.shape
        new_cp_f = np.empty((nu, nv, 3), dtype=np.float64)
        new_w_f = np.empty((nu, nv), dtype=np.float64)
        new_cp_ex: list[tuple[tuple[ExactScalar, ...], ...]] = []
        new_w_ex: list[tuple[ExactScalar, ...]] = []
        for i in range(nu):
            row_cp: list[tuple[ExactScalar, ...]] = []
            row_w: list[ExactScalar] = []
            for j in range(nv):
                pid = int(idx_grid[i, j])
                rep = pool_to_pole_rep.get(pid, pid)
                new_cp_f[i, j] = canon_cp_f[rep]
                new_w_f[i, j] = canon_w_f[pid]
                row_cp.append(canon_cp_ex[rep])
                row_w.append(canon_w_ex[pid])
            new_cp_ex.append(tuple(row_cp))
            new_w_ex.append(tuple(row_w))
        canonical.append(
            BSplineSurfacePatch(
                new_cp_f,
                new_w_f,
                patch.u_knots,
                patch.v_knots,
                patch.u_degree,
                patch.v_degree,
                exact_control_points=tuple(new_cp_ex),
                exact_weights=tuple(new_w_ex),
                exact_u_knots=patch.exact_u_knot_bank,
                exact_v_knots=patch.exact_v_knot_bank,
            )
        )
    return tuple(canonical)


def _register_brep_corner_vertices(
    builder: _Builder,
    patches: Sequence[BSplineSurfacePatch],
    host_indices: Sequence[np.ndarray],
    pool_to_pole_rep: dict[int, int],
    /,
) -> dict[int, int]:
    """Register canonical corner vertices, collapsing pole groups to one B-Rep vertex."""
    pool_to_vertex: dict[int, int] = {}
    corner_coords = ((0, 0), (-1, 0), (-1, -1), (0, -1))
    for p_idx, patch in enumerate(patches):
        idx_grid = host_indices[p_idx]
        for cu, cv in corner_coords:
            canon_id = pool_to_pole_rep.get(int(idx_grid[cu, cv]), int(idx_grid[cu, cv]))
            if canon_id in pool_to_vertex:
                continue
            pt = np.asarray(patch.control_points[cu, cv], dtype=np.float64)
            ex = patch.exact_control_points[cu][cv]
            e0, e1, e2 = ex[0], ex[1], ex[2]
            exact_pt: tuple[Fraction, Fraction, Fraction] | None = (
                (e0, e1, e2)
                if (
                    isinstance(e0, Fraction)
                    and isinstance(e1, Fraction)
                    and isinstance(e2, Fraction)
                )
                else None
            )
            if exact_pt is not None:
                rounded = np.asarray(
                    (float(exact_pt[0]), float(exact_pt[1]), float(exact_pt[2])),
                    dtype=np.float64,
                )
                if not np.array_equal(rounded, pt):
                    exact_pt = None
            pool_to_vertex[canon_id] = builder.vertex(pt, exact_point=exact_pt)
    return pool_to_vertex


def _register_brep_edges(
    builder: _Builder,
    patches: Sequence[BSplineSurfacePatch],
    host_indices: Sequence[np.ndarray],
    adjacencies: Sequence[UntrimmedPatchAdjacency],
    pool_to_pole_rep: dict[int, int],
    pool_to_vertex: dict[int, int],
    degenerate_side_set: frozenset[tuple[int, int]],
    /,
) -> dict[tuple[int, int], tuple[int, bool]]:
    """Build canonical degenerate and non-degenerate edges keyed by ``(patch, side)``."""
    adj_lookup: dict[tuple[int, int], UntrimmedPatchAdjacency] = {}
    for adj in adjacencies:
        adj_lookup[(adj.left_patch, adj.left_side)] = adj
        adj_lookup[(adj.right_patch, adj.right_side)] = adj

    side_edge_map: dict[tuple[int, int], tuple[int, bool]] = {}
    for p_idx, patch in enumerate(patches):
        idx_grid = host_indices[p_idx]
        for side in range(4):
            if (p_idx, side) in side_edge_map:
                continue
            seq = _side_pool_sequence(idx_grid, side)
            canon_seq = tuple(pool_to_pole_rep.get(pid, pid) for pid in seq)
            if (p_idx, side) in degenerate_side_set or len(set(canon_seq)) == 1:
                continue
            curve = _patch_boundary_curve_exact(patch, side)
            v_start = pool_to_vertex[canon_seq[0]]
            v_end = pool_to_vertex[canon_seq[-1]]
            e_id = builder.edge(curve, 0.0, 1.0, v_start, v_end)
            side_edge_map[(p_idx, side)] = (e_id, True)
            adj = adj_lookup.get((p_idx, side))
            if adj is not None:
                other = (
                    (adj.right_patch, adj.right_side)
                    if (adj.left_patch, adj.left_side) == (p_idx, side)
                    else (adj.left_patch, adj.left_side)
                )
                if other != (p_idx, side):
                    side_edge_map[other] = (e_id, adj.orientation_sign > 0)
    return side_edge_map


@final
class UntrimmedBRepAtlas(StrictModule, NonTrainableState):
    """Watertight untrimmed multi-patch NURBS atlas backed by a shared homogeneous pool."""

    __strict_contract__ = True

    homogeneous_pool: Float64[UntrimmedPoolDim, Literal[4]]
    patches: tuple[BSplineSurfacePatch, ...]
    patch_pool_indices: tuple[Array, ...]
    parent_face_indices: tuple[int, ...] = eqx.field(static=True)
    parent_entity_ids: tuple[BRepEntityId, ...] = eqx.field(static=True)
    physical_tags: tuple[str, ...] = eqx.field(static=True)
    adjacencies: tuple[UntrimmedPatchAdjacency, ...] = eqx.field(static=True)
    evidence: UntrimmedBRepEvidence
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    is_solid: bool = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    atlas_id: str = eqx.field(static=True)
    pole_vertex_groups: tuple[tuple[int, ...], ...] = eqx.field(static=True, default=())
    degenerate_sides: tuple[tuple[int, int], ...] = eqx.field(static=True, default=())

    @checked
    def __init__(
        self,
        *,
        homogeneous_pool: ArrayLike,
        patches: Sequence[BSplineSurfacePatch],
        patch_pool_indices: Sequence[ArrayLike],
        parent_face_indices: Sequence[int],
        parent_entity_ids: Sequence[BRepEntityId],
        physical_tags: Sequence[str],
        adjacencies: Sequence[UntrimmedPatchAdjacency],
        evidence: UntrimmedBRepEvidence,
        coordinate_contract: SpatialCoordinateContract,
        is_solid: bool,
        source_model_id: str,
        atlas_id: str,
        pole_vertex_groups: Sequence[Sequence[int]] = (),
        degenerate_sides: Sequence[tuple[int, int]] = (),
    ) -> None:
        if not isinstance(is_solid, bool):
            raise TypeError("is_solid must be a boolean.")
        pool = jnp.asarray(homogeneous_pool, dtype=jnp.float64)
        patches_ = tuple(patches)
        indices_ = tuple(jnp.asarray(idx, dtype=jnp.int32) for idx in patch_pool_indices)
        parent_faces_ = tuple(
            _require_int(face, "parent_face_indices") for face in parent_face_indices
        )
        parent_entities_ = tuple(parent_entity_ids)
        tags_ = tuple(str(tag) for tag in physical_tags)
        adjacencies_ = tuple(adjacencies)
        count = len(patches_)
        if (
            len(indices_) != count
            or len(parent_faces_) != count
            or len(parent_entities_) != count
            or len(tags_) != count
        ):
            raise ValueError("Per-patch metadata tables must align with patches.")
        pool_size = pool.shape[0] if pool.ndim == 2 else 0
        for patch, idx in zip(patches_, indices_, strict=True):
            if not isinstance(patch, BSplineSurfacePatch):
                raise TypeError(
                    "All atlas patches must be BSplineSurfacePatch instances."
                )
            expected_shape = (
                patch.control_points.shape[0],
                patch.control_points.shape[1],
            )
            if idx.shape != expected_shape:
                raise ValueError(
                    "Each patch_pool_indices array must match its patch control-grid shape."
                )
            idx_host = np.asarray(idx, dtype=np.int32)
            if idx_host.size > 0 and (
                int(np.min(idx_host)) < 0 or int(np.max(idx_host)) >= pool_size
            ):
                raise ValueError(
                    "patch_pool_indices contains an out-of-range pool index."
                )
        pole_groups_ = _validate_pole_vertex_groups(pole_vertex_groups, pool_size)
        deg_sides_ = _validate_degenerate_sides(degenerate_sides, count)
        self.homogeneous_pool = pool
        self.patches = patches_
        self.patch_pool_indices = indices_
        self.parent_face_indices = parent_faces_
        self.parent_entity_ids = parent_entities_
        self.physical_tags = tags_
        self.adjacencies = adjacencies_
        self.evidence = evidence
        self.coordinate_contract = coordinate_contract
        self.is_solid = is_solid
        self.source_model_id = str(source_model_id)
        self.atlas_id = str(atlas_id)
        self.pole_vertex_groups = pole_groups_
        self.degenerate_sides = deg_sides_

    @property
    def num_patches(self) -> int:
        return len(self.patches)

    @property
    def num_pool_points(self) -> int:
        return self.homogeneous_pool.shape[0]

    def realize_patches(
        self, homogeneous_pool: ArrayLike | None = None, /
    ) -> tuple[_RealizedBSplineSurfacePatch, ...]:
        """Gather per-patch rational surfaces from ``homogeneous_pool`` in pure JAX."""
        from ._differentiable import _RealizedBSplineSurfacePatch

        pool = (
            self.homogeneous_pool
            if homogeneous_pool is None
            else jnp.asarray(homogeneous_pool, dtype=jnp.float64)
        )
        if pool.shape != self.homogeneous_pool.shape:
            raise ValueError(
                f"homogeneous_pool must have shape {self.homogeneous_pool.shape}; "
                f"got {pool.shape}."
            )
        pool = eqx.error_if(
            pool,
            jnp.any(~jnp.isfinite(pool)) | jnp.any(pool[:, 3] <= 0.0),
            "UntrimmedBRepAtlas homogeneous weights must be finite and strictly positive.",
        )
        realized: list[_RealizedBSplineSurfacePatch] = []
        for patch, pool_idx in zip(self.patches, self.patch_pool_indices, strict=True):
            hom = pool[pool_idx]
            weights = hom[..., 3]
            control_points = hom[..., :3] / weights[..., None]
            realized.append(
                _RealizedBSplineSurfacePatch(
                    control_points,
                    weights,
                    patch.u_knots,
                    patch.v_knots,
                    patch.u_degree,
                    patch.v_degree,
                    parameter_domain=patch.parameter_domain,
                )
            )
        return tuple(realized)

    def to_boundary_atlas(
        self, homogeneous_pool: ArrayLike | None = None, /
    ) -> BoundaryAtlas:
        """Construct an untrimmed ``BoundaryAtlas`` over ``[0, 1]^2`` charts."""
        patches: tuple[AbstractSurfacePatch, ...] = (
            self.patches
            if homogeneous_pool is None
            else self.realize_patches(homogeneous_pool)
        )
        bounds = jnp.asarray(
            tuple(
                ((0.0, 0.0), (1.0, 1.0))
                if patch.parameter_domain is None
                else patch.parameter_domain
                for patch in self.patches
            ),
            dtype=jnp.float64,
        ).reshape((len(self.patches), 2, 2))
        return BoundaryAtlas(
            BRepBoundaryMap(patches, bounds),
            source_entity_ids=jnp.asarray(self.parent_face_indices, dtype=jnp.int32),
            source_id=self.atlas_id,
            physical_tags=self.physical_tags,
            orientation=jnp.ones((len(self.patches),), dtype=jnp.float64),
            trim_domains=tuple(None for _ in self.patches),
        )

    def to_brep_model(self, /, *, source_id: str | None = None) -> BRepModel:
        """Construct an untrimmed watertight ``BRepModel`` from this atlas."""
        builder = _Builder()
        host_indices = tuple(
            np.asarray(idx, dtype=np.int32) for idx in self.patch_pool_indices
        )
        pool_to_pole_rep = {
            pid: group[0] for group in self.pole_vertex_groups for pid in group
        }
        canon_patches = _canonicalize_brep_patches_by_pool(
            self.patches, host_indices, pool_to_pole_rep
        )
        pool_to_vertex = _register_brep_corner_vertices(
            builder, canon_patches, host_indices, pool_to_pole_rep
        )
        side_edge_map = _register_brep_edges(
            builder,
            canon_patches,
            host_indices,
            self.adjacencies,
            pool_to_pole_rep,
            pool_to_vertex,
            frozenset(self.degenerate_sides),
        )
        unit_bounds = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
        for p_idx, patch in enumerate(canon_patches):
            loop_coedges = [
                builder.coedge(e_id, sense, pcurve)
                for side in range(4)
                if (p_idx, side) in side_edge_map
                for e_id, aligned in (side_edge_map[(p_idx, side)],)
                for pcurve, sense in (_side_pcurve_and_sense(side, aligned),)
            ]
            builder.face(patch, unit_bounds, 1, self.physical_tags[p_idx], [loop_coedges])

        is_closed_solid = (
            self.is_solid and self.evidence.watertight and len(self.patches) > 0
        )
        geometry, patches_out, bounds_out, orientations_out, tags_out, _ = (
            builder.geometry(solid=is_closed_solid)
        )
        return assemble_brep_model(
            geometry,
            patches_out,
            bounds_out,
            orientations_out,
            tags_out,
            coordinate_contract=self.coordinate_contract,
            source_id=source_id or f"untrimmed:{self.atlas_id[:16]}",
            trim_domains=tuple(None for _ in patches_out),
        )


# ---------------------------------------------------------------------------
# Exact Fraction curve & surface refinement helpers


def _knot_multiplicity_frac(knots: tuple[Fraction, ...], u: Fraction) -> int:
    return sum(1 for k in knots if k == u)


def _extract_exact_curve_subinterval_frac(
    curve: _ExactCurve, f0: Fraction, f1: Fraction, /
) -> _ExactCurve:
    """Exact Fraction Boehm knot-insertion subinterval extraction mapped to ``[0, 1]``."""
    p = curve.degree
    dom_lo = curve.knots[p]
    dom_hi = curve.knots[curve.num_control_points]
    u0 = dom_lo + f0 * (dom_hi - dom_lo)
    u1 = dom_lo + f1 * (dom_hi - dom_lo)
    working = curve
    if u0 > dom_lo or any(k != dom_lo for k in working.knots[: p + 1]):
        mult0 = _knot_multiplicity_frac(working.knots, u0)
        if mult0 < p:
            working = _insert_knot(working, u0, p - mult0)
            mult0 = p
        first0 = working.knots.index(u0)
        start0 = first0 + mult0 - p - 1
        working = _ExactCurve(
            degree=p,
            knots=(u0,) * (p + 1) + working.knots[first0 + mult0 :],
            hom_points=working.hom_points[start0:],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    n_cur = working.num_control_points
    if u1 < dom_hi or any(k != dom_hi for k in working.knots[n_cur : n_cur + p + 1]):
        mult1 = _knot_multiplicity_frac(working.knots, u1)
        if mult1 < p:
            working = _insert_knot(working, u1, p - mult1)
        first1 = working.knots.index(u1)
        working = _ExactCurve(
            degree=p,
            knots=working.knots[:first1] + (u1,) * (p + 1),
            hom_points=working.hom_points[:first1],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    return _ExactCurve(
        degree=working.degree,
        knots=_remap_exact_knots(working.knots, _ZERO, _ONE),
        hom_points=working.hom_points,
        dim=working.dim,
        conversion_error=working.conversion_error,
    )


def _reverse_exact_curve(curve: _ExactCurve, /) -> _ExactCurve:
    """Reverse an ``_ExactCurve`` over ``[0, 1]`` exactly."""
    lo = curve.knots[curve.degree]
    hi = curve.knots[curve.num_control_points]
    rev_knots = tuple(lo + hi - k for k in reversed(curve.knots))
    return _ExactCurve(
        degree=curve.degree,
        knots=_remap_exact_knots(rev_knots, _ZERO, _ONE),
        hom_points=tuple(reversed(curve.hom_points)),
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )


def _exact_curve_to_bspline(curve: _ExactCurve, /) -> BSplineCurve:
    """Convert an ``_ExactCurve`` to a ``BSplineCurve`` with exact Fraction metadata."""
    exact_pts = tuple(
        tuple(pt[d] / pt[curve.dim] for d in range(curve.dim)) for pt in curve.hom_points
    )
    exact_w = tuple(pt[curve.dim] for pt in curve.hom_points)
    pts_arr = np.asarray([[float(c) for c in pt] for pt in exact_pts], dtype=np.float64)
    w_arr = np.asarray([float(w) for w in exact_w], dtype=np.float64)
    k_arr = np.asarray([float(k) for k in curve.knots], dtype=np.float64)
    return BSplineCurve(
        pts_arr,
        w_arr,
        k_arr,
        curve.degree,
        exact_control_points=exact_pts,
        exact_weights=exact_w,
        exact_knots=curve.knots,
    )


def _straight_rational_curve(
    p0: np.ndarray, w0: Fraction, p1: np.ndarray, w1: Fraction, /
) -> _ExactCurve:
    """Exact degree-1 rational Bezier segment from ``(p0, w0)`` to ``(p1, w1)``."""
    f_p0 = tuple(_float_to_fraction(float(x)) for x in p0)
    f_p1 = tuple(_float_to_fraction(float(x)) for x in p1)
    h0 = tuple(c * w0 for c in f_p0) + (w0,)
    h1 = tuple(c * w1 for c in f_p1) + (w1,)
    return _ExactCurve(
        degree=1,
        knots=(_ZERO, _ZERO, _ONE, _ONE),
        hom_points=(h0, h1),
        dim=len(f_p0),
        conversion_error=0.0,
    )


def _degenerate_exact_curve(pt: np.ndarray, w: Fraction, /) -> _ExactCurve:
    """Constant degree-1 rational curve collapsed at a single vertex."""
    f_pt = tuple(_float_to_fraction(float(x)) for x in pt)
    h = tuple(c * w for c in f_pt) + (w,)
    return _ExactCurve(
        degree=1,
        knots=(_ZERO, _ZERO, _ONE, _ONE),
        hom_points=(h, h),
        dim=len(f_pt),
        conversion_error=0.0,
    )


def _refine_exact_curve_to_target(
    curve: _ExactCurve, target_degree: int, target_knots: tuple[Fraction, ...], /
) -> _ExactCurve:
    """Exact degree elevation + knot insertion of ``curve`` to ``(target_degree, target_knots)``."""
    cur = curve
    if target_degree > cur.degree:
        cur = _elevate_degree(cur, target_degree)
    if cur.knots == target_knots:
        return cur
    unique_targets = sorted(set(target_knots))
    for k in unique_targets:
        need = _knot_multiplicity_frac(target_knots, k) - _knot_multiplicity_frac(
            cur.knots, k
        )
        if need > 0:
            cur = _insert_knot(cur, k, need)
    return cur


def _refine_exact_surface_axis(
    surf: _ExactSurface,
    axis: int,
    target_degree: int,
    target_knots: tuple[Fraction, ...],
    /,
) -> _ExactSurface:
    """Exact degree elevation + knot insertion along axis 0 (u) or axis 1 (v)."""
    if axis == 0:
        if surf.u_degree == target_degree and surf.u_knots == target_knots:
            return surf
        refined_cols = [
            _refine_exact_curve_to_target(
                surf.u_isoparametric(j), target_degree, target_knots
            )
            for j in range(surf.num_v)
        ]
        new_nu = refined_cols[0].num_control_points
        hom_grid = tuple(
            tuple(
                (
                    refined_cols[j].hom_points[i][0],
                    refined_cols[j].hom_points[i][1],
                    refined_cols[j].hom_points[i][2],
                    refined_cols[j].hom_points[i][3],
                )
                for j in range(surf.num_v)
            )
            for i in range(new_nu)
        )
        return _ExactSurface(
            u_degree=target_degree,
            v_degree=surf.v_degree,
            u_knots=refined_cols[0].knots,
            v_knots=surf.v_knots,
            hom_grid=hom_grid,
        )
    if surf.v_degree == target_degree and surf.v_knots == target_knots:
        return surf
    refined_rows = [
        _refine_exact_curve_to_target(
            surf.v_isoparametric(i), target_degree, target_knots
        )
        for i in range(surf.num_u)
    ]
    hom_grid = tuple(
        tuple((pt[0], pt[1], pt[2], pt[3]) for pt in refined_rows[i].hom_points)
        for i in range(surf.num_u)
    )
    return _ExactSurface(
        u_degree=surf.u_degree,
        v_degree=target_degree,
        u_knots=surf.u_knots,
        v_knots=refined_rows[0].knots,
        hom_grid=hom_grid,
    )


def _exact_surface_side_curve(surf: _ExactSurface, side: int, /) -> _ExactCurve:
    """Return the exact boundary curve of ``surf`` on side ``0=v0, 1=u1, 2=v1, 3=u0``."""
    if side == 0:
        return surf.u_isoparametric(0)
    if side == 1:
        return surf.v_isoparametric(surf.num_u - 1)
    if side == 2:
        return surf.u_isoparametric(surf.num_v - 1)
    if side == 3:
        return surf.v_isoparametric(0)
    raise ValueError("Patch side must be in {0, 1, 2, 3}.")


def _flip_exact_surface_u(surf: _ExactSurface, /) -> _ExactSurface:
    """Reverse parameter axis ``u`` of ``_ExactSurface`` exactly."""
    u_lo = surf.u_knots[surf.u_degree]
    u_hi = surf.u_knots[surf.num_u]
    flipped_u = _remap_exact_knots(
        tuple(u_lo + u_hi - k for k in reversed(surf.u_knots)), _ZERO, _ONE
    )
    return _ExactSurface(
        u_degree=surf.u_degree,
        v_degree=surf.v_degree,
        u_knots=flipped_u,
        v_knots=surf.v_knots,
        hom_grid=tuple(reversed(surf.hom_grid)),
    )


def _extract_exact_surface_subbox_frac(
    surf: _ExactSurface,
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    /,
) -> _ExactSurface:
    """Exact Fraction subpatch extraction over ``[u0, u1] x [v0, v1]`` mapped to ``[0, 1]^2``."""
    u_cols = [
        _extract_exact_curve_subinterval_frac(surf.u_isoparametric(j), u0, u1)
        for j in range(surf.num_v)
    ]
    new_u_knots = u_cols[0].knots
    new_nu = u_cols[0].num_control_points
    v_rows = [
        _extract_exact_curve_subinterval_frac(
            _ExactCurve(
                degree=surf.v_degree,
                knots=surf.v_knots,
                hom_points=tuple(u_cols[j].hom_points[i] for j in range(surf.num_v)),
                dim=3,
            ),
            v0,
            v1,
        )
        for i in range(new_nu)
    ]
    new_v_knots = v_rows[0].knots
    hom_grid = tuple(
        tuple((pt[0], pt[1], pt[2], pt[3]) for pt in v_rows[i].hom_points)
        for i in range(new_nu)
    )
    return _ExactSurface(
        u_degree=surf.u_degree,
        v_degree=surf.v_degree,
        u_knots=new_u_knots,
        v_knots=new_v_knots,
        hom_grid=hom_grid,
    )


# ---------------------------------------------------------------------------
# Internal quad / UV-domain data structures


type _EdgeKey = tuple[object, ...]
type _VertexKey = tuple[object, ...]


@dataclass(frozen=True)
class _EdgeRef:
    edge_index: int
    f0: Fraction
    f1: Fraction
    sense: int  # +1 traverses f0 -> f1, -1 traverses f1 -> f0


@dataclass(frozen=True)
class _UVSegment:
    start_uv: np.ndarray
    end_uv: np.ndarray
    start_key: _VertexKey
    end_key: _VertexKey
    pcurve_chain: _PCurveChain
    edge_ref: _EdgeRef | None
    internal_key: _EdgeKey | None
    is_degenerate: bool = False
    degenerate_vertex: int = -1

    def canonical_edge_key(self) -> tuple[_EdgeKey, int]:
        """Return ``(canonical_key, direction_sign)`` where +1 matches canonical traversal."""
        if self.is_degenerate:
            return ("degenerate", self.degenerate_vertex), 1
        if self.edge_ref is not None:
            return (
                ("brep", self.edge_ref.edge_index, self.edge_ref.f0, self.edge_ref.f1),
                self.edge_ref.sense,
            )
        if self.internal_key is not None:
            key_body, direction = self.internal_key
            if isinstance(key_body, tuple) and isinstance(direction, int):
                return key_body, direction
            return self.internal_key, 1
        raise RuntimeError("A UV segment must own a B-Rep edge, internal edge, or pole.")

    def reversed(self) -> _UVSegment:
        rev_chain = _reverse_pcurve_chain(self.pcurve_chain)
        rev_ref = (
            None
            if self.edge_ref is None
            else _EdgeRef(
                self.edge_ref.edge_index,
                self.edge_ref.f0,
                self.edge_ref.f1,
                -self.edge_ref.sense,
            )
        )
        rev_internal: _EdgeKey | None = None
        if self.internal_key is not None:
            key_body, direction = self.internal_key
            if isinstance(key_body, tuple) and isinstance(direction, int):
                rev_internal = (key_body, -direction)
            else:
                rev_internal = (self.internal_key, -1)
        return _UVSegment(
            start_uv=self.end_uv,
            end_uv=self.start_uv,
            start_key=self.end_key,
            end_key=self.start_key,
            pcurve_chain=rev_chain,
            edge_ref=rev_ref,
            internal_key=rev_internal,
            is_degenerate=self.is_degenerate,
            degenerate_vertex=self.degenerate_vertex,
        )


@dataclass
class _QuadCandidate:
    face_index: int
    parent_orient: int
    sides: list[_UVSegment]  # [south(v=0), east(u=1), north(v=1), west(u=0)] increasing
    corner_keys: tuple[_VertexKey, _VertexKey, _VertexKey, _VertexKey]
    exact_surface: _ExactSurface | None
    is_fast_path: bool
    has_degenerate_edge: bool
    boundary_curves: list[_ExactCurve] | None = None
    refusal_reason: str = ""


def _line_pcurve_chain(p0: np.ndarray, p1: np.ndarray, /) -> _PCurveChain:
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    return ((LineCurve(a, b - a), 0.0, 1.0, False),)


def _reverse_pcurve_chain(chain: _PCurveChain, /) -> _PCurveChain:
    return tuple((curve, t0, t1, not rev) for curve, t0, t1, rev in reversed(chain))


def _sub_pcurve_chain(chain: _PCurveChain, f0: Fraction, f1: Fraction, /) -> _PCurveChain:
    """Slice a single- or multi-segment ``_PCurveChain`` over ``[f0, f1]`` in ``[0, 1]``."""
    n = len(chain)
    s0 = float(f0) * float(n)
    s1 = float(f1) * float(n)
    out: list[tuple[AbstractCurve, float, float, bool]] = []
    for idx, (curve, t0, t1, rev) in enumerate(chain):
        a = max(0.0, s0 - float(idx))
        b = min(1.0, s1 - float(idx))
        if b > a + 1.0e-15:
            if not rev:
                out.append((curve, t0 + a * (t1 - t0), t0 + b * (t1 - t0), False))
            else:
                out.append((curve, t1 - b * (t1 - t0), t1 - a * (t1 - t0), True))
    if not out:
        curve, t0, t1, rev = chain[0]
        mid = 0.5 * (float(f0) + float(f1))
        tm = t1 - mid * (t1 - t0) if rev else t0 + mid * (t1 - t0)
        out.append((curve, tm, tm, rev))
    return tuple(out)


def _eval_chain_pt_and_tan(
    chain: _PCurveChain, s: float, /
) -> tuple[np.ndarray, np.ndarray]:
    from ._coons_reparam import _eval_pcurve_chain_with_deriv

    return _eval_pcurve_chain_with_deriv(chain, s)


def _is_straight_pcurve_chain(chain: _PCurveChain, /) -> bool:
    return all(isinstance(curve, (LineCurve, ExactLineCurve)) for curve, _, _, _ in chain)


# ---------------------------------------------------------------------------
# Rectangular fast-path inspection and splitting


@dataclass(frozen=True)
class _RectSideBinding:
    side: int
    edge_index: int
    edge_sense_along_axis: int  # +1 if edge parameter increases along increasing u/v
    is_degenerate: bool
    degenerate_vertex: int
    start_v: int
    end_v: int


@dataclass(frozen=True)
class _RectFaceInfo:
    face_index: int
    exact_surface: _ExactSurface
    periodic_u: bool
    periodic_v: bool
    sides: tuple[_RectSideBinding, _RectSideBinding, _RectSideBinding, _RectSideBinding]


def _is_affine_linear_pcurve(pcurve: AbstractCurve, /) -> bool:
    """Return True if ``pcurve`` is strictly affine-linear in its parameter."""
    if isinstance(pcurve, (LineCurve, ExactLineCurve, ConicRootLinePCurve)):
        return True
    if isinstance(pcurve, AffinePCurve):
        return _is_affine_linear_pcurve(pcurve.curve)
    if isinstance(pcurve, PeriodicPCurve):
        return _is_affine_linear_pcurve(pcurve.source_curve)
    if isinstance(pcurve, PlacedCurve):
        return _is_affine_linear_pcurve(pcurve.definition)
    if isinstance(pcurve, BSplineCurve):
        if pcurve.degree != 1 or pcurve.control_points.shape[0] != 2:
            return False
        w = np.asarray(pcurve.weights, dtype=np.float64)
        return bool(np.allclose(w, w[0], rtol=1.0e-12, atol=1.0e-12))
    return False


def _match_rect_side_direction(
    bbox: np.ndarray,
    pts: np.ndarray,
    fixed_axis: int,
    fixed_val: float,
    span_lo: float,
    span_hi: float,
    tol_fixed: float,
    tol_span: float,
    /,
) -> int | None:
    span_axis = 1 - fixed_axis
    in_span = (
        bbox[0, span_axis] >= span_lo - tol_span
        and bbox[1, span_axis] <= span_hi + tol_span
    )
    on_fixed = (
        abs(bbox[0, fixed_axis] - fixed_val) <= tol_fixed
        and abs(bbox[1, fixed_axis] - fixed_val) <= tol_fixed
    )
    if not (in_span and on_fixed):
        return None
    p0 = float(pts[0, span_axis])
    p1 = float(pts[1, span_axis])
    if abs(p0 - span_lo) <= tol_span and abs(p1 - span_hi) <= tol_span:
        return 1
    if abs(p0 - span_hi) <= tol_span and abs(p1 - span_lo) <= tol_span:
        return -1
    return None


def _classify_coedge_rect_side(
    pcurve: AbstractCurve,
    t0: float,
    t1: float,
    bounds: np.ndarray,
    /,
) -> tuple[int, int] | None:
    """Match a linear p-curve to one box side (0=v0,1=u1,2=v1,3=u0) and axis direction."""
    if not _is_affine_linear_pcurve(pcurve):
        return None
    u_lo, v_lo = float(bounds[0, 0]), float(bounds[0, 1])
    u_hi, v_hi = float(bounds[1, 0]), float(bounds[1, 1])
    tol_u = 1.0e-8 * max(1.0, abs(u_hi - u_lo))
    tol_v = 1.0e-8 * max(1.0, abs(v_hi - v_lo))
    bbox = np.asarray(pcurve.bounding_box(t0, t1), dtype=np.float64)
    ts = np.asarray((t0, t1), dtype=np.float64)
    pts = np.asarray(
        pcurve.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
    )
    side_specs = (
        (0, 1, v_lo, u_lo, u_hi, tol_v, tol_u),
        (1, 0, u_hi, v_lo, v_hi, tol_u, tol_v),
        (2, 1, v_hi, u_lo, u_hi, tol_v, tol_u),
        (3, 0, u_lo, v_lo, v_hi, tol_u, tol_v),
    )
    for side, fixed_axis, fixed_val, span_lo, span_hi, tol_fixed, tol_span in side_specs:
        direction = _match_rect_side_direction(
            bbox, pts, fixed_axis, fixed_val, span_lo, span_hi, tol_fixed, tol_span
        )
        if direction is not None:
            return side, direction
    return None


def _can_convert_single_nurbs(patch: AbstractSurfacePatch, /) -> bool:
    if isinstance(patch, TSplineSurfacePatch):
        return False
    if isinstance(patch, OffsetSurface):
        return patch.analytic_equivalent() is not None
    return True


def _inspect_rectangular_face(model: BRepModel, face: int, /) -> _RectFaceInfo | None:
    """Return ``_RectFaceInfo`` if face ``face`` covers its full rectangular parameter box."""
    loops = model.geometry.face_loops[face]
    if len(loops) != 1 or len(loops[0]) != 4:
        return None
    patch = model.patches[face]
    if not _can_convert_single_nurbs(patch):
        return None
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    g = model.geometry
    side_bindings: dict[int, _RectSideBinding] = {}
    for ce in loops[0]:
        e_idx = g.coedge_edges[ce]
        t0, t1 = float(g.edge_ranges[e_idx, 0]), float(g.edge_ranges[e_idx, 1])
        classified = _classify_coedge_rect_side(g.pcurves[ce], t0, t1, bounds)
        if classified is None:
            return None
        side, axis_dir = classified
        if side in side_bindings:
            return None
        v0, v1 = g.edge_vertices[e_idx]
        is_deg = g.edge_curves[e_idx] < 0
        side_bindings[side] = _RectSideBinding(
            side=side,
            edge_index=e_idx,
            edge_sense_along_axis=axis_dir,
            is_degenerate=is_deg,
            degenerate_vertex=v0 if is_deg else -1,
            start_v=v0 if axis_dir > 0 else v1,
            end_v=v1 if axis_dir > 0 else v0,
        )
    if len(side_bindings) != 4:
        return None
    converted = surface_patch_to_nurbs(
        patch, bounds, orientation=1, normalize_domain=True
    )
    if len(converted) != 1:
        return None
    exact_surf = _bspline_surface_to_exact_raw(converted[0])
    periods = patch.periods
    du = float(bounds[1, 0] - bounds[0, 0])
    dv = float(bounds[1, 1] - bounds[0, 1])
    periodic_u = periods[0] is not None and abs(du - float(periods[0])) <= 1.0e-7 * max(
        1.0, abs(float(periods[0]))
    )
    periodic_v = periods[1] is not None and abs(dv - float(periods[1])) <= 1.0e-7 * max(
        1.0, abs(float(periods[1]))
    )
    return _RectFaceInfo(
        face_index=face,
        exact_surface=exact_surf,
        periodic_u=periodic_u,
        periodic_v=periodic_v,
        sides=(
            side_bindings[0],
            side_bindings[1],
            side_bindings[2],
            side_bindings[3],
        ),
    )


def _rect_vertex_key(
    info: _RectFaceInfo,
    u_breaks: tuple[Fraction, ...],
    v_breaks: tuple[Fraction, ...],
    iu: int,
    iv: int,
    /,
) -> _VertexKey:
    """Canonical topological vertex key on a split rectangular fast-path face."""
    s0, s1, s2, s3 = info.sides
    nu_cells = len(u_breaks) - 1
    nv_cells = len(v_breaks) - 1
    fu, fv = u_breaks[iu], v_breaks[iv]
    if iv == 0 and s0.is_degenerate:
        return ("brep_v", s0.degenerate_vertex)
    if iv == nv_cells and s2.is_degenerate:
        return ("brep_v", s2.degenerate_vertex)
    if iu == nu_cells and s1.is_degenerate:
        return ("brep_v", s1.degenerate_vertex)
    if iu == 0 and s3.is_degenerate:
        return ("brep_v", s3.degenerate_vertex)
    if iu == 0 and iv == 0:
        return ("brep_v", s0.start_v)
    if iu == nu_cells and iv == 0:
        return ("brep_v", s0.end_v)
    if iu == nu_cells and iv == nv_cells:
        return ("brep_v", s2.end_v)
    if iu == 0 and iv == nv_cells:
        return ("brep_v", s2.start_v)
    if iv == 0:
        return (
            "brep_e_pt",
            s0.edge_index,
            fu if s0.edge_sense_along_axis > 0 else (_ONE - fu),
        )
    if iv == nv_cells:
        return (
            "brep_e_pt",
            s2.edge_index,
            fu if s2.edge_sense_along_axis > 0 else (_ONE - fu),
        )
    if iu == nu_cells:
        return (
            "brep_e_pt",
            s1.edge_index,
            fv if s1.edge_sense_along_axis > 0 else (_ONE - fv),
        )
    if iu == 0:
        return (
            "brep_e_pt",
            s3.edge_index,
            fv if s3.edge_sense_along_axis > 0 else (_ONE - fv),
        )
    return ("rect_int_v", info.face_index, iu, iv)


def _rect_boundary_edge_ref(
    binding: _RectSideBinding, fa: Fraction, fb: Fraction, /
) -> tuple[_EdgeRef | None, _EdgeKey | None, bool, int]:
    if binding.is_degenerate:
        return None, None, True, binding.degenerate_vertex
    if binding.edge_sense_along_axis > 0:
        return _EdgeRef(binding.edge_index, fa, fb, 1), None, False, -1
    return _EdgeRef(binding.edge_index, _ONE - fb, _ONE - fa, -1), None, False, -1


def _build_rect_cell_quad(
    info: _RectFaceInfo,
    orient: int,
    bounds: np.ndarray,
    u_breaks: tuple[Fraction, ...],
    v_breaks: tuple[Fraction, ...],
    iu: int,
    iv: int,
    /,
) -> _QuadCandidate:
    face = info.face_index
    u_lo, v_lo = float(bounds[0, 0]), float(bounds[0, 1])
    du, dv = float(bounds[1, 0] - bounds[0, 0]), float(bounds[1, 1] - bounds[0, 1])
    s0, s1, s2, s3 = info.sides
    nu_cells, nv_cells = len(u_breaks) - 1, len(v_breaks) - 1
    ua, ub = u_breaks[iu], u_breaks[iu + 1]
    va, vb = v_breaks[iv], v_breaks[iv + 1]

    sub = _extract_exact_surface_subbox_frac(info.exact_surface, ua, ub, va, vb)
    p00 = np.asarray((u_lo + float(ua) * du, v_lo + float(va) * dv), dtype=np.float64)
    p10 = np.asarray((u_lo + float(ub) * du, v_lo + float(va) * dv), dtype=np.float64)
    p11 = np.asarray((u_lo + float(ub) * du, v_lo + float(vb) * dv), dtype=np.float64)
    p01 = np.asarray((u_lo + float(ua) * du, v_lo + float(vb) * dv), dtype=np.float64)

    k00 = _rect_vertex_key(info, u_breaks, v_breaks, iu, iv)
    k10 = _rect_vertex_key(info, u_breaks, v_breaks, iu + 1, iv)
    k11 = _rect_vertex_key(info, u_breaks, v_breaks, iu + 1, iv + 1)
    k01 = _rect_vertex_key(info, u_breaks, v_breaks, iu, iv + 1)

    r_s = (
        _rect_boundary_edge_ref(s0, ua, ub)
        if iv == 0
        else (None, (("rect_h", face, iu, iv), 1), False, -1)
    )
    r_n = (
        _rect_boundary_edge_ref(s2, ua, ub)
        if iv + 1 == nv_cells
        else (None, (("rect_h", face, iu, iv + 1), 1), False, -1)
    )
    r_w = (
        _rect_boundary_edge_ref(s3, va, vb)
        if iu == 0
        else (None, (("rect_v", face, iu, iv), 1), False, -1)
    )
    r_e = (
        _rect_boundary_edge_ref(s1, va, vb)
        if iu + 1 == nu_cells
        else (None, (("rect_v", face, iu + 1, iv), 1), False, -1)
    )
    seg_s = _UVSegment(p00, p10, k00, k10, _line_pcurve_chain(p00, p10), *r_s)
    seg_e = _UVSegment(p10, p11, k10, k11, _line_pcurve_chain(p10, p11), *r_e)
    seg_n = _UVSegment(p01, p11, k01, k11, _line_pcurve_chain(p01, p11), *r_n)
    seg_w = _UVSegment(p00, p01, k00, k01, _line_pcurve_chain(p00, p01), *r_w)

    if orient < 0:
        sub = _flip_exact_surface_u(sub)
        seg_s, seg_e, seg_n, seg_w = seg_s.reversed(), seg_w, seg_n.reversed(), seg_e
        k00, k10, k11, k01 = k10, k00, k01, k11

    has_deg = any(s.is_degenerate for s in (seg_s, seg_e, seg_n, seg_w))
    return _QuadCandidate(
        face_index=face,
        parent_orient=orient,
        sides=[seg_s, seg_e, seg_n, seg_w],
        corner_keys=(k00, k10, k11, k01),
        exact_surface=sub,
        is_fast_path=True,
        has_degenerate_edge=has_deg,
    )


def _split_rectangular_face_to_quads(
    model: BRepModel,
    info: _RectFaceInfo,
    u_breaks: tuple[Fraction, ...],
    v_breaks: tuple[Fraction, ...],
    /,
) -> list[_QuadCandidate]:
    """Slice a rectangular fast-path face along ``u_breaks x v_breaks`` with outward orientation."""
    face = info.face_index
    orient = int(round(float(np.asarray(model.orientation[face], dtype=np.float64))))
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    return [
        _build_rect_cell_quad(info, orient, bounds, u_breaks, v_breaks, iu, iv)
        for iu in range(len(u_breaks) - 1)
        for iv in range(len(v_breaks) - 1)
    ]


# ---------------------------------------------------------------------------
# Trimmed face UV loop extraction, exact-predicate hole bridging & quad meshing


def _signed_area_2d(points: np.ndarray, /) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _loop_signed_area_sampled(segments: Sequence[_UVSegment], /) -> float:
    samples: list[np.ndarray] = []
    for seg in segments:
        for s in (0.0, 0.25, 0.5, 0.75):
            pt, _ = _eval_chain_pt_and_tan(seg.pcurve_chain, s)
            samples.append(pt)
    if len(samples) < 3:
        return 0.0
    return _signed_area_2d(np.asarray(samples, dtype=np.float64))


def _is_conic_pcurve(curve: AbstractCurve, /) -> bool:
    if isinstance(curve, PlacedCurve):
        return _is_conic_pcurve(curve.definition)
    return isinstance(curve, (CircleCurve, EllipseCurve, HyperbolaCurve))


def _normalize_trimmed_pcurve(
    pcurve: AbstractCurve, t0: float, t1: float, /
) -> tuple[AbstractCurve, float, float]:
    """Convert conic 2D p-curves to matching rational NURBS over ``[0, 1]``."""
    if _is_conic_pcurve(pcurve):
        return curve_to_nurbs(pcurve, (t0, t1), normalize_domain=True), 0.0, 1.0
    return pcurve, t0, t1


def _extract_coedge_uv_segments(
    model: BRepModel,
    ce: int,
    edge_splits: dict[int, set[Fraction]],
    /,
) -> list[_UVSegment]:
    """Extract split ``_UVSegment``s for one coedge, preserving non-zero UV pole edges."""
    g = model.geometry
    e_idx = g.coedge_edges[ce]
    sense = int(g.coedge_senses[ce])
    raw_pcurve = g.pcurves[ce]
    raw_t0, raw_t1 = float(g.edge_ranges[e_idx, 0]), float(g.edge_ranges[e_idx, 1])
    v0, v1 = g.edge_vertices[e_idx]
    if g.edge_curves[e_idx] < 0:
        chain_deg: _PCurveChain = ((raw_pcurve, raw_t0, raw_t1, sense < 0),)
        start_uv, _ = _eval_chain_pt_and_tan(chain_deg, 0.0)
        end_uv, _ = _eval_chain_pt_and_tan(chain_deg, 1.0)
        if float(np.linalg.norm(end_uv - start_uv)) <= 1.0e-12:
            return []
        pole_key: _VertexKey = ("brep_v", v0)
        return [
            _UVSegment(
                start_uv=start_uv,
                end_uv=end_uv,
                start_key=pole_key,
                end_key=pole_key,
                pcurve_chain=chain_deg,
                edge_ref=None,
                internal_key=None,
                is_degenerate=True,
                degenerate_vertex=v0,
            )
        ]
    pcurve, t0, t1 = _normalize_trimmed_pcurve(raw_pcurve, raw_t0, raw_t1)
    splits = sorted(
        {
            _ZERO,
            _ONE,
            *(f for f in edge_splits.get(e_idx, ()) if _ZERO < f < _ONE),
        }
    )
    intervals = (
        list(zip(splits[:-1], splits[1:], strict=True))
        if sense > 0
        else list(reversed(list(zip(splits[:-1], splits[1:], strict=True))))
    )
    out: list[_UVSegment] = []
    for fa, fb in intervals:
        t_a = t0 + float(fa) * (t1 - t0)
        t_b = t0 + float(fb) * (t1 - t0)
        if sense > 0:
            sk: _VertexKey = ("brep_v", v0) if fa == _ZERO else ("brep_e_pt", e_idx, fa)
            ek: _VertexKey = ("brep_v", v1) if fb == _ONE else ("brep_e_pt", e_idx, fb)
            chain: _PCurveChain = ((pcurve, t_a, t_b, False),)
        else:
            sk = ("brep_v", v1) if fb == _ONE else ("brep_e_pt", e_idx, fb)
            ek = ("brep_v", v0) if fa == _ZERO else ("brep_e_pt", e_idx, fa)
            chain = ((pcurve, t_a, t_b, True),)
        start_uv, _ = _eval_chain_pt_and_tan(chain, 0.0)
        end_uv, _ = _eval_chain_pt_and_tan(chain, 1.0)
        out.append(
            _UVSegment(
                start_uv=start_uv,
                end_uv=end_uv,
                start_key=sk,
                end_key=ek,
                pcurve_chain=chain,
                edge_ref=_EdgeRef(e_idx, fa, fb, sense),
                internal_key=None,
            )
        )
    return out


def _extract_face_uv_loops(
    model: BRepModel,
    face: int,
    edge_splits: dict[int, set[Fraction]],
    /,
) -> tuple[list[_UVSegment], list[list[_UVSegment]]]:
    """Extract oriented CCW outer loop and CW hole loops of ``_UVSegment``s."""
    loops_out: list[tuple[float, list[_UVSegment]]] = []
    for loop in model.geometry.face_loops[face]:
        segs = [
            seg
            for ce in loop
            for seg in _extract_coedge_uv_segments(model, ce, edge_splits)
        ]
        loops_out.append((_loop_signed_area_sampled(segs), segs))

    outer_idx = max(range(len(loops_out)), key=lambda i: abs(loops_out[i][0]))
    outer_area, outer_segs = loops_out[outer_idx]
    if outer_area < 0.0:
        outer_segs = [s.reversed() for s in reversed(outer_segs)]
    holes: list[list[_UVSegment]] = []
    for idx, (area, segs) in enumerate(loops_out):
        if idx == outer_idx:
            continue
        if area > 0.0:
            segs = [s.reversed() for s in reversed(segs)]
        holes.append(segs)
    return outer_segs, holes


def _orient2d_sign(a: np.ndarray, b: np.ndarray, c: np.ndarray, /) -> int:
    res = orient2d(a, b, c, mode=PredicateMode.EXACT)
    return int(np.asarray(res.signs).item())


def _segment_contact(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, /
) -> int:
    res = segment_intersections_2d(a, b, c, d, mode=PredicateMode.EXACT)
    return int(np.asarray(res.status).item())


def _point_in_ccw_cone(
    prev_pt: np.ndarray, curr_pt: np.ndarray, next_pt: np.ndarray, target: np.ndarray, /
) -> bool:
    """True iff ray ``curr_pt -> target`` enters the strict interior of a CCW corner."""
    turn = _orient2d_sign(prev_pt, curr_pt, next_pt)
    left_of_in = _orient2d_sign(prev_pt, curr_pt, target) > 0
    left_of_out = _orient2d_sign(curr_pt, next_pt, target) > 0
    if turn >= 0:
        return left_of_in and left_of_out
    return left_of_in or left_of_out


def _ray_in_ccw_corner_cone(
    seg_in: _UVSegment, seg_out: _UVSegment, target: np.ndarray, /
) -> bool:
    """Curve-tangent-aware interior visibility cone test at a CCW corner."""
    curr_pt = seg_out.start_uv
    if _is_straight_pcurve_chain(seg_in.pcurve_chain):
        prev_pt = seg_in.start_uv
    else:
        _, t_in = _eval_chain_pt_and_tan(seg_in.pcurve_chain, 1.0)
        n_in = float(np.linalg.norm(t_in))
        prev_pt = curr_pt - (t_in / n_in) if n_in > 1.0e-15 else seg_in.start_uv
    if _is_straight_pcurve_chain(seg_out.pcurve_chain):
        next_pt = seg_out.end_uv
    else:
        _, t_out = _eval_chain_pt_and_tan(seg_out.pcurve_chain, 0.0)
        n_out = float(np.linalg.norm(t_out))
        next_pt = curr_pt + (t_out / n_out) if n_out > 1.0e-15 else seg_out.end_uv
    return _point_in_ccw_cone(prev_pt, curr_pt, next_pt, target)


def _curved_segment_subchords(
    seg: _UVSegment, num_subchords: int = 16, /
) -> list[tuple[np.ndarray, np.ndarray]]:
    pts = [
        _eval_chain_pt_and_tan(seg.pcurve_chain, k / float(num_subchords))[0]
        for k in range(num_subchords + 1)
    ]
    pts[0] = seg.start_uv
    pts[-1] = seg.end_uv
    return list(zip(pts[:-1], pts[1:], strict=True))


def _bridge_is_valid(
    p_a: np.ndarray,
    p_b: np.ndarray,
    key_a: _VertexKey,
    key_b: _VertexKey,
    all_segments: Sequence[_UVSegment],
    /,
) -> bool:
    """Certify with exact predicates that segment ``(p_a, p_b)`` crosses no boundary edge."""
    for seg in all_segments:
        shares_start = seg.start_key in (key_a, key_b)
        shares_end = seg.end_key in (key_a, key_b)
        if shares_start and shares_end:
            return False
        if _is_straight_pcurve_chain(seg.pcurve_chain):
            status = _segment_contact(p_a, p_b, seg.start_uv, seg.end_uv)
            if shares_start or shares_end:
                if status not in (
                    SegmentIntersectionStatus.DISJOINT,
                    SegmentIntersectionStatus.ENDPOINT_CONTACT,
                ):
                    return False
            elif status != SegmentIntersectionStatus.DISJOINT:
                return False
            continue
        subchords = _curved_segment_subchords(seg)
        last_idx = len(subchords) - 1
        for s_idx, (qa, qb) in enumerate(subchords):
            status = _segment_contact(p_a, p_b, qa, qb)
            allows_endpoint = (s_idx == 0 and shares_start) or (
                s_idx == last_idx and shares_end
            )
            if allows_endpoint:
                if status not in (
                    SegmentIntersectionStatus.DISJOINT,
                    SegmentIntersectionStatus.ENDPOINT_CONTACT,
                ):
                    return False
            elif status != SegmentIntersectionStatus.DISJOINT:
                return False
    return True


def _point_in_polygon_uv(pt: np.ndarray, loop: Sequence[_UVSegment], /) -> bool:
    """Ray-casting point-in-polygon test in 2D UV space."""
    px, py = float(pt[0]), float(pt[1])
    inside = False
    for seg in loop:
        x0, y0 = float(seg.start_uv[0]), float(seg.start_uv[1])
        x1, y1 = float(seg.end_uv[0]), float(seg.end_uv[1])
        if (y0 > py) != (y1 > py):
            x_int = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            if px < x_int:
                inside = not inside
    return inside


def _find_visible_bridges(
    outer: list[_UVSegment],
    hole: list[_UVSegment],
    all_segments: Sequence[_UVSegment],
    /,
) -> list[tuple[int, int, float]]:
    """Find valid visible bridge pairs ``(outer_idx, hole_idx, dist)`` sorted by quality."""
    n_out = len(outer)
    n_hole = len(hole)
    candidates: list[tuple[float, int, int]] = []
    for hi in range(n_hole):
        h_in = hole[(hi - 1) % n_hole]
        h_out = hole[hi]
        h_curr = h_out.start_uv
        h_key = h_out.start_key
        for oi in range(n_out):
            o_in = outer[(oi - 1) % n_out]
            o_out = outer[oi]
            o_curr = o_out.start_uv
            o_key = o_out.start_key
            if not _ray_in_ccw_corner_cone(o_in, o_out, h_curr):
                continue
            if not _ray_in_ccw_corner_cone(h_in, h_out, o_curr):
                continue
            if _bridge_is_valid(o_curr, h_curr, o_key, h_key, all_segments):
                dist = float(np.linalg.norm(o_curr - h_curr))
                candidates.append((dist, oi, hi))
    candidates.sort(key=lambda item: (round(item[0], 10), item[1], item[2]))
    return [(oi, hi, dist) for dist, oi, hi in candidates]


def _split_loop_with_two_bridges(
    outer: list[_UVSegment],
    hole: list[_UVSegment],
    oi1: int,
    hi1: int,
    oi2: int,
    hi2: int,
    face_index: int,
    counter: list[int],
    /,
) -> tuple[list[_UVSegment], list[_UVSegment]]:
    """Split an outer+hole annulus into two strictly simple CCW polygons via 2 bridges."""
    b1_id = counter[0]
    counter[0] += 1
    b2_id = counter[0]
    counter[0] += 1

    o1, o2 = outer[oi1], outer[oi2]
    h1, h2 = hole[hi1], hole[hi2]
    b1_fwd = _UVSegment(
        o1.start_uv,
        h1.start_uv,
        o1.start_key,
        h1.start_key,
        _line_pcurve_chain(o1.start_uv, h1.start_uv),
        None,
        (("bridge", face_index, b1_id), 1),
    )
    b1_rev = b1_fwd.reversed()
    b2_fwd = _UVSegment(
        o2.start_uv,
        h2.start_uv,
        o2.start_key,
        h2.start_key,
        _line_pcurve_chain(o2.start_uv, h2.start_uv),
        None,
        (("bridge", face_index, b2_id), 1),
    )
    b2_rev = b2_fwd.reversed()

    def slice_cyc(seq: list[_UVSegment], start: int, stop: int) -> list[_UVSegment]:
        n = len(seq)
        out: list[_UVSegment] = []
        idx = start
        while idx != stop:
            out.append(seq[idx])
            idx = (idx + 1) % n
        return out

    # Poly A: outer[oi1 -> oi2], b2(o2 -> h2), hole[hi2 -> hi1], b1_rev(h1 -> o1)
    poly_a = [*slice_cyc(outer, oi1, oi2), b2_fwd, *slice_cyc(hole, hi2, hi1), b1_rev]
    # Poly B: outer[oi2 -> oi1], b1(o1 -> h1), hole[hi1 -> hi2], b2_rev(h2 -> o2)
    poly_b = [*slice_cyc(outer, oi2, oi1), b1_fwd, *slice_cyc(hole, hi1, hi2), b2_rev]
    return poly_a, poly_b


def _bridge_holes_exact(
    outer: list[_UVSegment],
    holes: list[list[_UVSegment]],
    face_index: int,
    counter: list[int],
    /,
) -> list[list[_UVSegment]]:
    """Decompose a multi-loop UV face with holes into simple CCW polygons."""
    if not holes:
        return [outer]
    # Sort holes deterministically by descending rightmost u-coordinate.
    ordered_holes = sorted(
        holes,
        key=lambda h: (
            -max(float(s.start_uv[0]) for s in h),
            min(float(s.start_uv[1]) for s in h),
        ),
    )
    regions: list[tuple[list[_UVSegment], list[list[_UVSegment]]]] = [
        (outer, ordered_holes)
    ]
    simple_polygons: list[list[_UVSegment]] = []
    while regions:
        reg_outer, reg_holes = regions.pop(0)
        if not reg_holes:
            simple_polygons.append(reg_outer)
            continue
        hole = reg_holes[0]
        rest = reg_holes[1:]
        all_segs = [*reg_outer, *(s for h in reg_holes for s in h)]
        bridges = _find_visible_bridges(reg_outer, hole, all_segs)
        if not bridges:
            raise ValueError(
                f"Could not find a visible bridge for hole on face {face_index}."
            )
        # Prefer two vertex-disjoint non-crossing bridges producing two strictly simple polygons.
        chosen_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
        oi1, hi1, _ = bridges[0]
        p_o1, p_h1 = reg_outer[oi1].start_uv, hole[hi1].start_uv
        for oi2, hi2, _ in bridges[1:]:
            if oi2 == oi1 or hi2 == hi1:
                continue
            p_o2, p_h2 = reg_outer[oi2].start_uv, hole[hi2].start_uv
            if (
                _segment_contact(p_o1, p_h1, p_o2, p_h2)
                == SegmentIntersectionStatus.DISJOINT
            ):
                chosen_pair = ((oi1, hi1), (oi2, hi2))
                break
        if chosen_pair is not None:
            (a_o, a_h), (b_o, b_h) = chosen_pair
            poly_a, poly_b = _split_loop_with_two_bridges(
                reg_outer, hole, a_o, a_h, b_o, b_h, face_index, counter
            )
            holes_a: list[list[_UVSegment]] = []
            holes_b: list[list[_UVSegment]] = []
            for h in rest:
                probe = h[0].start_uv
                if _point_in_polygon_uv(probe, poly_a):
                    holes_a.append(h)
                else:
                    holes_b.append(h)
            regions.append((poly_a, holes_a))
            regions.append((poly_b, holes_b))
            continue
        # Fallback: single-bridge splice (weakly simple polygon handled by index-based ear clipping).
        b_id = counter[0]
        counter[0] += 1
        o_seg = reg_outer[oi1]
        h_seg = hole[hi1]
        b_fwd = _UVSegment(
            o_seg.start_uv,
            h_seg.start_uv,
            o_seg.start_key,
            h_seg.start_key,
            _line_pcurve_chain(o_seg.start_uv, h_seg.start_uv),
            None,
            (("bridge", face_index, b_id), 1),
        )
        b_rev = b_fwd.reversed()
        merged = [
            *reg_outer[:oi1],
            b_fwd,
            *hole[hi1:],
            *hole[:hi1],
            b_rev,
            *reg_outer[oi1:],
        ]
        regions.append((merged, rest))
    return simple_polygons


def _triangle_min_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray, /) -> float:
    e0 = b - a
    e1 = c - b
    e2 = a - c
    n0 = float(np.linalg.norm(e0))
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if min(n0, n1, n2) <= 1.0e-15:
        return 0.0
    c0 = max(-1.0, min(1.0, float(np.dot(e0, -e2)) / (n0 * n2)))
    c1 = max(-1.0, min(1.0, float(np.dot(-e0, e1)) / (n0 * n1)))
    c2 = max(-1.0, min(1.0, float(np.dot(-e1, e2)) / (n1 * n2)))
    return min(math.acos(c0), math.acos(c1), math.acos(c2))


def _is_valid_ear(work: Sequence[_UVSegment], idx: int, /) -> bool:
    n = len(work)
    seg_prev = work[(idx - 1) % n]
    seg_curr = work[idx]
    a, b, c = seg_prev.start_uv, seg_curr.start_uv, seg_curr.end_uv
    if _orient2d_sign(a, b, c) <= 0:
        return False
    tri_keys = (seg_prev.start_key, seg_curr.start_key, seg_curr.end_key)
    skip = ((idx - 1) % n, idx, (idx + 1) % n)
    for j in range(n):
        if j in skip or work[j].start_key in tri_keys:
            continue
        pj = work[j].start_uv
        if (
            _orient2d_sign(a, b, pj) >= 0
            and _orient2d_sign(b, c, pj) >= 0
            and _orient2d_sign(c, a, pj) >= 0
        ):
            return False
    return True


def _select_best_ear(work: Sequence[_UVSegment], /) -> int:
    n = len(work)
    best_ear = -1
    best_score = -1.0
    for i in range(n):
        if not _is_valid_ear(work, i):
            continue
        score = _triangle_min_angle(
            work[(i - 1) % n].start_uv, work[i].start_uv, work[i].end_uv
        )
        if score > best_score:
            best_score = score
            best_ear = i
    return best_ear


def _ear_clip_polygon_exact(
    loop: list[_UVSegment],
    face_index: int,
    counter: list[int],
    /,
) -> list[list[_UVSegment]]:
    """Ear-clip a CCW polygon into triangles using exact ``orient2d`` predicates."""
    work = list(loop)
    triangles: list[list[_UVSegment]] = []
    pts_init = np.asarray([s.start_uv for s in work], dtype=np.float64)
    if len({s.start_key for s in work}) == len(work) and len(work) >= 3:
        simplicity = polygon_simplicity_2d(pts_init, mode=PredicateMode.EXACT)
        if (
            int(np.asarray(simplicity.status).item())
            == PolygonSimplicityStatus.SELF_INTERSECTING
        ):
            raise ValueError(f"Face {face_index} loop is self-intersecting in UV space.")

    while len(work) > 3:
        n = len(work)
        i = _select_best_ear(work)
        if i < 0:
            raise ValueError(
                f"Ear-clipping failed to find a convex ear on face {face_index}."
            )
        seg_prev = work[(i - 1) % n]
        seg_curr = work[i]
        d_id = counter[0]
        counter[0] += 1
        diag_ca = _UVSegment(
            seg_curr.end_uv,
            seg_prev.start_uv,
            seg_curr.end_key,
            seg_prev.start_key,
            _line_pcurve_chain(seg_curr.end_uv, seg_prev.start_uv),
            None,
            (("diag", face_index, d_id), 1),
        )
        diag_ac = diag_ca.reversed()
        triangles.append([seg_prev, seg_curr, diag_ca])
        if i == 0:
            work = [diag_ac, *work[1 : n - 1]]
        else:
            work = [*work[: i - 1], diag_ac, *work[i + 1 :]]
    if len(work) == 3:
        triangles.append(work)
    return triangles


def _quad_min_angle(pts: Sequence[np.ndarray], /) -> float:
    angles: list[float] = []
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        if _orient2d_sign(p_prev, p_curr, p_next) <= 0:
            return -1.0
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if min(n1, n2) <= 1.0e-15:
            return -1.0
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
        angles.append(math.acos(cos_a))
    return min(angles)


def _merge_triangles_to_quads(
    triangles: list[list[_UVSegment]], /
) -> list[list[_UVSegment]]:
    """Greedily merge pairs of adjacent triangles into strictly convex quads."""
    active: list[list[_UVSegment] | None] = [list(tri) for tri in triangles]
    # Map internal canonical edge key -> list of (tri_idx, local_edge_idx)
    edge_owners: dict[_EdgeKey, list[tuple[int, int]]] = {}
    for t_idx, tri in enumerate(triangles):
        for e_loc, seg in enumerate(tri):
            if seg.internal_key is not None and seg.edge_ref is None:
                key, _ = seg.canonical_edge_key()
                edge_owners.setdefault(key, []).append((t_idx, e_loc))

    merges: list[tuple[float, int, int, int, int]] = []
    for owners in edge_owners.values():
        if len(owners) != 2:
            continue
        (t1, e1), (t2, e2) = owners
        tri1 = triangles[t1]
        tri2 = triangles[t2]
        # Merged CCW quad sequence: tri1 edges after e1, then tri2 edges after e2.
        q_segs = [
            tri1[(e1 + 1) % 3],
            tri1[(e1 + 2) % 3],
            tri2[(e2 + 1) % 3],
            tri2[(e2 + 2) % 3],
        ]
        q_pts = [s.start_uv for s in q_segs]
        min_ang = _quad_min_angle(q_pts)
        if min_ang > math.radians(15.0):
            merges.append((min_ang, t1, e1, t2, e2))

    merges.sort(key=lambda item: (-round(item[0], 10), item[1], item[3]))
    used: set[int] = set()
    elements: list[list[_UVSegment]] = []
    for _, t1, e1, t2, e2 in merges:
        if t1 in used or t2 in used:
            continue
        tri1 = active[t1]
        tri2 = active[t2]
        if tri1 is None or tri2 is None:
            continue
        used.add(t1)
        used.add(t2)
        active[t1] = None
        active[t2] = None
        elements.append(
            [
                tri1[(e1 + 1) % 3],
                tri1[(e1 + 2) % 3],
                tri2[(e2 + 1) % 3],
                tri2[(e2 + 2) % 3],
            ]
        )
    for elem in active:
        if elem is not None:
            elements.append(elem)
    return elements


def _split_uv_segment_midpoint(
    seg: _UVSegment,
    face_index: int,
    edge_splits: dict[int, set[Fraction]],
    /,
) -> tuple[_UVSegment, _UVSegment]:
    """Split a ``_UVSegment`` at exact parameter midpoint ``1/2``."""
    mid_uv, _ = _eval_chain_pt_and_tan(seg.pcurve_chain, 0.5)
    c_first = _sub_pcurve_chain(seg.pcurve_chain, _ZERO, _HALF)
    c_second = _sub_pcurve_chain(seg.pcurve_chain, _HALF, _ONE)
    if seg.edge_ref is not None:
        fm = (seg.edge_ref.f0 + seg.edge_ref.f1) / 2
        edge_splits.setdefault(seg.edge_ref.edge_index, set()).add(fm)
        mid_key: _VertexKey = ("brep_e_pt", seg.edge_ref.edge_index, fm)
        if seg.edge_ref.sense > 0:
            ref1 = _EdgeRef(seg.edge_ref.edge_index, seg.edge_ref.f0, fm, 1)
            ref2 = _EdgeRef(seg.edge_ref.edge_index, fm, seg.edge_ref.f1, 1)
        else:
            ref1 = _EdgeRef(seg.edge_ref.edge_index, fm, seg.edge_ref.f1, -1)
            ref2 = _EdgeRef(seg.edge_ref.edge_index, seg.edge_ref.f0, fm, -1)
        return (
            _UVSegment(seg.start_uv, mid_uv, seg.start_key, mid_key, c_first, ref1, None),
            _UVSegment(mid_uv, seg.end_uv, mid_key, seg.end_key, c_second, ref2, None),
        )
    key_body, direction = seg.canonical_edge_key()
    mid_key = ("int_mid", key_body)
    if direction > 0:
        ik1: _EdgeKey = ((key_body, 0), 1)
        ik2: _EdgeKey = ((key_body, 1), 1)
    else:
        ik1 = ((key_body, 1), -1)
        ik2 = ((key_body, 0), -1)
    return (
        _UVSegment(seg.start_uv, mid_uv, seg.start_key, mid_key, c_first, None, ik1),
        _UVSegment(mid_uv, seg.end_uv, mid_key, seg.end_key, c_second, None, ik2),
    )


def _conforming_centroid_quad_split(
    elements: list[list[_UVSegment]],
    face_index: int,
    counter: list[int],
    edge_splits: dict[int, set[Fraction]],
    /,
) -> list[list[_UVSegment]]:
    """Conformingly split all triangles (3 quads) and quads (4 quads) around centroids."""
    quads: list[list[_UVSegment]] = []
    for elem_idx, elem in enumerate(elements):
        k = len(elem)
        centroid = np.mean(
            np.asarray([s.start_uv for s in elem], dtype=np.float64), axis=0
        )
        c_key: _VertexKey = ("centroid", face_index, elem_idx)
        halves = [
            _split_uv_segment_midpoint(seg, face_index, edge_splits) for seg in elem
        ]
        # Spokes from each edge midpoint to centroid
        spokes_to_c: list[_UVSegment] = []
        for s_idx, (h1, _) in enumerate(halves):
            sp_id = counter[0]
            counter[0] += 1
            spokes_to_c.append(
                _UVSegment(
                    h1.end_uv,
                    centroid,
                    h1.end_key,
                    c_key,
                    _line_pcurve_chain(h1.end_uv, centroid),
                    None,
                    (("spoke", face_index, sp_id), 1),
                )
            )
        for i in range(k):
            prev_i = (i - 1) % k
            quads.append(
                [
                    halves[i][0],
                    spokes_to_c[i],
                    spokes_to_c[prev_i].reversed(),
                    halves[prev_i][1],
                ]
            )
    return quads


def _has_smooth_corner(loop4: Sequence[_UVSegment], /) -> bool:
    """True if any corner of a 4-sided loop has nearly collinear tangents (>= 150 deg)."""
    for i in range(4):
        _, t_in = _eval_chain_pt_and_tan(loop4[(i - 1) % 4].pcurve_chain, 1.0)
        _, t_out = _eval_chain_pt_and_tan(loop4[i].pcurve_chain, 0.0)
        n_in = float(np.linalg.norm(t_in))
        n_out = float(np.linalg.norm(t_out))
        if n_in <= 1.0e-15 or n_out <= 1.0e-15:
            return True
        # Interior angle cos(pi - theta) = -dot(t_in_unit, t_out_unit); smooth => t_in ~ t_out => dot ~ +1
        dot = float(np.dot(t_in / n_in, t_out / n_out))
        if dot >= -_SMOOTH_CORNER_COS_THRESHOLD:
            return True
    return False


def _o_grid_4sided_disk(
    loop4: Sequence[_UVSegment],
    face_index: int,
    counter: list[int],
    /,
) -> list[list[_UVSegment]]:
    """Build a strictly convex 5-quad O-grid inside a 4-segment smooth curved loop."""
    corners = [s.start_uv for s in loop4]
    center = 0.25 * (corners[0] + corners[1] + corners[2] + corners[3])
    alpha = 0.5
    inner_pts = [center + alpha * (v - center) for v in corners]
    inner_keys: list[_VertexKey] = [("ogrid_in", face_index, k) for k in range(4)]

    inner_edges: list[_UVSegment] = []
    radial_edges: list[_UVSegment] = []
    for k in range(4):
        kp1 = (k + 1) % 4
        eid_in = counter[0]
        counter[0] += 1
        inner_edges.append(
            _UVSegment(
                inner_pts[k],
                inner_pts[kp1],
                inner_keys[k],
                inner_keys[kp1],
                _line_pcurve_chain(inner_pts[k], inner_pts[kp1]),
                None,
                (("ogrid_inner", face_index, eid_in), 1),
            )
        )
        eid_rad = counter[0]
        counter[0] += 1
        radial_edges.append(
            _UVSegment(
                inner_pts[k],
                corners[k],
                inner_keys[k],
                loop4[k].start_key,
                _line_pcurve_chain(inner_pts[k], corners[k]),
                None,
                (("ogrid_rad", face_index, eid_rad), 1),
            )
        )

    quads: list[list[_UVSegment]] = [list(inner_edges)]
    for k in range(4):
        kp1 = (k + 1) % 4
        # CCW outer ring quad: inner_k -> outer_k -> outer_{k+1} -> inner_{k+1}
        quads.append(
            [
                radial_edges[k],
                loop4[k],
                radial_edges[kp1].reversed(),
                inner_edges[k].reversed(),
            ]
        )
    return quads


def _ccw_quad_loop_to_candidate(
    face_index: int,
    parent_orient: int,
    ccw_edges: Sequence[_UVSegment],
    /,
) -> _QuadCandidate:
    """Convert CCW 4-edge loop ``[e0, e1, e2, e3]`` to oriented Coons sides ``[s, e, n, w]``."""
    # In CCW order: e0 = south(0->1), e1 = east(1->2), e2 = north_rev(2->3), e3 = west_rev(3->0)
    seg_s = ccw_edges[0]
    seg_e = ccw_edges[1]
    seg_n = ccw_edges[2].reversed()
    seg_w = ccw_edges[3].reversed()
    k00 = seg_s.start_key
    k10 = seg_s.end_key
    k11 = seg_e.end_key
    k01 = seg_w.end_key
    # Enforce body-outward normal dP/du x dP/dv matching parent_orient * (S_u x S_v).
    if parent_orient < 0:
        seg_s, seg_e, seg_n, seg_w = (
            seg_s.reversed(),
            seg_w,
            seg_n.reversed(),
            seg_e,
        )
        k00, k10, k11, k01 = k10, k00, k01, k11
    return _QuadCandidate(
        face_index=face_index,
        parent_orient=parent_orient,
        sides=[seg_s, seg_e, seg_n, seg_w],
        corner_keys=(k00, k10, k11, k01),
        exact_surface=None,
        is_fast_path=False,
        has_degenerate_edge=False,
    )


def _decompose_trimmed_face_elements(
    model: BRepModel,
    face: int,
    edge_splits: dict[int, set[Fraction]],
    /,
) -> tuple[list[list[_UVSegment]], list[int]]:
    """Decompose a trimmed face into base CCW triangles/quads before midpoint splitting."""
    outer, holes = _extract_face_uv_loops(model, face, edge_splits)
    counter = [0]
    if (
        not holes
        and len(outer) == 4
        and _quad_min_angle([s.start_uv for s in outer]) > 0.0
    ):
        if _has_smooth_corner(outer):
            return _o_grid_4sided_disk(outer, face, counter), counter
        return [outer], counter

    simple_polys = _bridge_holes_exact(outer, holes, face, counter)
    all_elements: list[list[_UVSegment]] = []
    for poly in simple_polys:
        if len(poly) == 4 and _quad_min_angle([s.start_uv for s in poly]) > 0.0:
            all_elements.append(poly)
            continue
        tris = _ear_clip_polygon_exact(poly, face, counter)
        all_elements.extend(_merge_triangles_to_quads(tris))
    return all_elements, counter


# ---------------------------------------------------------------------------
# Edge lifting, iterative opposite-side & shared-edge unification, and fitting


def _fit_internal_curved_edge_3d(
    patch: AbstractSurfacePatch,
    chain: _PCurveChain,
    w_start: Fraction,
    w_end: Fraction,
    /,
) -> _ExactCurve:
    """Fit a cubic rational 3D curve along an internal UV segment on a curved face."""
    if isinstance(patch, PlanePatch) and _is_straight_pcurve_chain(chain):
        uv0, _ = _eval_chain_pt_and_tan(chain, 0.0)
        uv1, _ = _eval_chain_pt_and_tan(chain, 1.0)
        p0 = eval_surface_patch_host(patch, uv0)[0]
        p1 = eval_surface_patch_host(patch, uv1)[0]
        return _straight_rational_curve(p0, w_start, p1, w_end)

    # Hermite cubic interpolation of P(0), P'(0), P'(1), P(1) with linear weight blend.
    uv0, duv0 = _eval_chain_pt_and_tan(chain, 0.0)
    uv1, duv1 = _eval_chain_pt_and_tan(chain, 1.0)
    p0 = eval_surface_patch_host(patch, uv0)[0]
    p1 = eval_surface_patch_host(patch, uv1)[0]
    j0 = eval_surface_patch_jacobian_host(patch, uv0)[0]
    j1 = eval_surface_patch_jacobian_host(patch, uv1)[0]
    dp0 = duv0[0] * j0[:, 0] + duv0[1] * j0[:, 1]
    dp1 = duv1[0] * j1[:, 0] + duv1[1] * j1[:, 1]
    q0 = p0
    q1 = p0 + dp0 / 3.0
    q2 = p1 - dp1 / 3.0
    q3 = p1
    weights = (
        w_start,
        (Fraction(2) * w_start + w_end) / Fraction(3),
        (w_start + Fraction(2) * w_end) / Fraction(3),
        w_end,
    )
    hom_pts: list[tuple[Fraction, ...]] = []
    for pt, w in zip((q0, q1, q2, q3), weights, strict=True):
        hom_pts.append(tuple(_float_to_fraction(float(c)) * w for c in pt) + (w,))
    knots = (_ZERO, _ZERO, _ZERO, _ZERO, _ONE, _ONE, _ONE, _ONE)
    return _ExactCurve(degree=3, knots=knots, hom_points=tuple(hom_pts), dim=3)


def _canonical_brep_edge_curves(
    model: BRepModel,
    rect_infos: dict[int, _RectFaceInfo],
    /,
) -> dict[int, _ExactCurve]:
    """Lift each non-degenerate B-Rep edge once in canonical ``[0, 1]`` orientation."""
    g = model.geometry
    curves: dict[int, _ExactCurve] = {}
    # Prefer exact boundary curves from rectangular fast-path surfaces so rational
    # weights match identically across curved-to-planar junctions (e.g. cylinder caps).
    for face in sorted(rect_infos):
        info = rect_infos[face]
        for side_idx, binding in enumerate(info.sides):
            if binding.is_degenerate or binding.edge_index in curves:
                continue
            c = _exact_surface_side_curve(info.exact_surface, side_idx)
            if binding.edge_sense_along_axis < 0:
                c = _reverse_exact_curve(c)
            curves[binding.edge_index] = c
    for e_idx, c_idx in enumerate(g.edge_curves):
        if c_idx < 0 or e_idx in curves:
            continue
        t0, t1 = float(g.edge_ranges[e_idx, 0]), float(g.edge_ranges[e_idx, 1])
        curves[e_idx] = _curve_to_exact_nurbs(
            g.curves[c_idx], (t0, t1), normalize_domain=True
        )
    return curves


def _harmonize_curve_endpoint_weights(
    sub: _ExactCurve, ws: Fraction, we: Fraction, /
) -> _ExactCurve:
    """Harmonize rational curve endpoint weights to match shared topological vertices."""
    w0 = sub.hom_points[0][3]
    w1 = sub.hom_points[-1][3]
    if w0 == ws and w1 == we:
        return sub
    if sub.degree == 1:
        p0 = np.asarray(
            [float(sub.hom_points[0][d] / w0) for d in range(3)], dtype=np.float64
        )
        p1 = np.asarray(
            [float(sub.hom_points[-1][d] / w1) for d in range(3)], dtype=np.float64
        )
        return _straight_rational_curve(p0, ws, p1, we)
    if w0 * we == w1 * ws:
        return _scale_hom_curve(sub, ws / w0)
    return sub


def _record_quad_vertex_weights(
    quads: list[_QuadCandidate], edge_curves: dict[int, _ExactCurve], /
) -> dict[_VertexKey, Fraction]:
    """Pass 1: lift fast-path surfaces and record canonical vertex weights."""
    vertex_weights: dict[_VertexKey, Fraction] = {}
    for quad in quads:
        if quad.exact_surface is not None:
            curves = [_exact_surface_side_curve(quad.exact_surface, s) for s in range(4)]
            quad.boundary_curves = curves
            for s_idx, seg in enumerate(quad.sides):
                c = curves[s_idx]
                vertex_weights.setdefault(seg.start_key, c.hom_points[0][3])
                vertex_weights.setdefault(seg.end_key, c.hom_points[-1][3])
            continue
        for seg in quad.sides:
            if seg.edge_ref is not None:
                sub = _extract_exact_curve_subinterval_frac(
                    edge_curves[seg.edge_ref.edge_index],
                    seg.edge_ref.f0,
                    seg.edge_ref.f1,
                )
                if seg.edge_ref.sense < 0:
                    sub = _reverse_exact_curve(sub)
                vertex_weights.setdefault(seg.start_key, sub.hom_points[0][3])
                vertex_weights.setdefault(seg.end_key, sub.hom_points[-1][3])
    return vertex_weights


def _lift_trimmed_side_curve(
    model: BRepModel,
    patch: AbstractSurfacePatch,
    seg: _UVSegment,
    edge_curves: dict[int, _ExactCurve],
    vertex_weights: dict[_VertexKey, Fraction],
    internal_cache: dict[_EdgeKey, _ExactCurve],
    /,
) -> _ExactCurve:
    if seg.is_degenerate:
        v_pt = np.asarray(
            model.geometry.vertex_points[seg.degenerate_vertex], dtype=np.float64
        )
        return _degenerate_exact_curve(v_pt, vertex_weights.get(seg.start_key, _ONE))
    if seg.edge_ref is not None:
        sub = _extract_exact_curve_subinterval_frac(
            edge_curves[seg.edge_ref.edge_index],
            seg.edge_ref.f0,
            seg.edge_ref.f1,
        )
        if seg.edge_ref.sense < 0:
            sub = _reverse_exact_curve(sub)
        ws = vertex_weights.get(seg.start_key, sub.hom_points[0][3])
        we = vertex_weights.get(seg.end_key, sub.hom_points[-1][3])
        return _harmonize_curve_endpoint_weights(sub, ws, we)
    ekey, direction = seg.canonical_edge_key()
    cached = internal_cache.get(ekey)
    if cached is not None:
        return cached if direction > 0 else _reverse_exact_curve(cached)
    ws = vertex_weights.get(seg.start_key, _ONE)
    we = vertex_weights.get(seg.end_key, _ONE)
    built = _fit_internal_curved_edge_3d(patch, seg.pcurve_chain, ws, we)
    internal_cache[ekey] = _reverse_exact_curve(built) if direction < 0 else built
    return built


def _lift_all_quad_boundaries(
    model: BRepModel,
    quads: list[_QuadCandidate],
    edge_curves: dict[int, _ExactCurve],
    /,
) -> None:
    """Populate canonical 3D ``boundary_curves`` on every quad candidate."""
    vertex_weights = _record_quad_vertex_weights(quads, edge_curves)
    internal_cache: dict[_EdgeKey, _ExactCurve] = {}
    for quad in quads:
        if quad.boundary_curves is not None:
            continue
        patch = model.patches[quad.face_index]
        quad.boundary_curves = [
            _lift_trimmed_side_curve(
                model, patch, seg, edge_curves, vertex_weights, internal_cache
            )
            for seg in quad.sides
        ]


def _collect_shared_side_pairs(
    quads: Sequence[_QuadCandidate], /
) -> list[tuple[int, int, int, int, int, int]]:
    """Pair patch sides sharing a canonical edge key.

    Returns ``(left_q, left_side, right_q, right_side, orientation_sign, brep_edge_idx)``.
    """
    buckets: dict[_EdgeKey, list[tuple[int, int, int, int]]] = {}
    for q_idx, quad in enumerate(quads):
        for side, seg in enumerate(quad.sides):
            if seg.is_degenerate:
                continue
            ekey, direction = seg.canonical_edge_key()
            brep_e = seg.edge_ref.edge_index if seg.edge_ref is not None else -1
            buckets.setdefault(ekey, []).append((q_idx, side, direction, brep_e))
    pairs: list[tuple[int, int, int, int, int, int]] = []
    for entries in buckets.values():
        if len(entries) != 2:
            continue
        entries_sorted = sorted(entries, key=lambda item: (item[0], item[1]))
        (qL, sL, dL, eL), (qR, sR, dR, _) = entries_sorted
        orient_sign = 1 if dL == dR else -1
        pairs.append((qL, sL, qR, sR, orient_sign, eL))
    pairs.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return pairs


def _sync_exact_surface_axis_curves(
    quad: _QuadCandidate,
    axis: int,
    target_degree: int,
    target_knots: tuple[Fraction, ...],
    /,
) -> None:
    if quad.exact_surface is None or quad.boundary_curves is None:
        return
    surf = _refine_exact_surface_axis(
        quad.exact_surface, axis, target_degree, target_knots
    )
    quad.exact_surface = surf
    for s_i in range(4):
        quad.boundary_curves[s_i] = _exact_surface_side_curve(surf, s_i)


def _unify_opposite_sides_pass(quads: list[_QuadCandidate], /) -> bool:
    changed = False
    for quad in quads:
        curves = quad.boundary_curves
        if curves is None:
            continue
        for axis, (a_idx, b_idx) in ((0, (0, 2)), (1, (3, 1))):
            ca, cb = curves[a_idx], curves[b_idx]
            if ca.degree == cb.degree and ca.knots == cb.knots:
                continue
            ua, ub = _unify_exact_curves((ca, cb))
            curves[a_idx] = ua
            curves[b_idx] = ub
            _sync_exact_surface_axis_curves(quad, axis, ua.degree, ua.knots)
            changed = True
    return changed


def _unify_shared_pairs_pass(
    quads: list[_QuadCandidate],
    shared_pairs: Sequence[tuple[int, int, int, int, int, int]],
    /,
) -> bool:
    changed = False
    for qL, sL, qR, sR, sign, _ in shared_pairs:
        cL_list = quads[qL].boundary_curves
        cR_list = quads[qR].boundary_curves
        if cL_list is None or cR_list is None:
            continue
        cL = cL_list[sL]
        cR_aligned = cR_list[sR] if sign > 0 else _reverse_exact_curve(cR_list[sR])
        if cL.degree == cR_aligned.degree and cL.knots == cR_aligned.knots:
            continue
        uL, uR_aligned = _unify_exact_curves((cL, cR_aligned))
        uR = uR_aligned if sign > 0 else _reverse_exact_curve(uR_aligned)
        cL_list[sL] = uL
        cR_list[sR] = uR
        _sync_exact_surface_axis_curves(
            quads[qL], 0 if sL in (0, 2) else 1, uL.degree, uL.knots
        )
        _sync_exact_surface_axis_curves(
            quads[qR], 0 if sR in (0, 2) else 1, uR.degree, uR.knots
        )
        changed = True
    return changed


def _unify_quad_edge_spaces(
    quads: list[_QuadCandidate],
    shared_pairs: Sequence[tuple[int, int, int, int, int, int]],
    max_rounds: int,
    /,
) -> bool:
    """Iteratively unify opposite-side and shared-edge degree/knot spaces."""
    for _ in range(max_rounds):
        changed_opp = _unify_opposite_sides_pass(quads)
        changed_adj = _unify_shared_pairs_pass(quads, shared_pairs)
        if not changed_opp and not changed_adj:
            return True
    return False


def _greville_abscissae_frac(
    knots: tuple[Fraction, ...], degree: int, /
) -> tuple[Fraction, ...]:
    n = len(knots) - degree - 1
    deg_f = Fraction(degree)
    return tuple(sum(knots[i + 1 : i + degree + 1], _ZERO) / deg_f for i in range(n))


def _planar_exact_coons_surface(
    c_south: _ExactCurve,
    c_east: _ExactCurve,
    c_north: _ExactCurve,
    c_west: _ExactCurve,
    /,
) -> BSplineSurfacePatch | None:
    """Exact homogeneous rational Coons blend for planar quads (exact Fraction arithmetic)."""
    gu = _greville_abscissae_frac(c_south.knots, c_south.degree)
    gv = _greville_abscissae_frac(c_west.knots, c_west.degree)
    nu = len(gu)
    nv = len(gv)
    h00 = c_south.hom_points[0]
    h10 = c_south.hom_points[-1]
    h01 = c_north.hom_points[0]
    h11 = c_north.hom_points[-1]
    grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for i in range(nu):
        u = gu[i]
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for j in range(nv):
            v = gv[j]
            if j == 0:
                pt = c_south.hom_points[i]
            elif j == nv - 1:
                pt = c_north.hom_points[i]
            elif i == 0:
                pt = c_west.hom_points[j]
            elif i == nu - 1:
                pt = c_east.hom_points[j]
            else:
                hs = c_south.hom_points[i]
                hn = c_north.hom_points[i]
                hw = c_west.hom_points[j]
                he = c_east.hom_points[j]
                pt = tuple(
                    (_ONE - v) * hs[d]
                    + v * hn[d]
                    + (_ONE - u) * hw[d]
                    + u * he[d]
                    - (_ONE - u) * (_ONE - v) * h00[d]
                    - u * (_ONE - v) * h10[d]
                    - (_ONE - u) * v * h01[d]
                    - u * v * h11[d]
                    for d in range(4)
                )
            if pt[3] <= _ZERO:
                return None
            row.append((pt[0], pt[1], pt[2], pt[3]))
        grid.append(tuple(row))
    surf = _ExactSurface(
        u_degree=c_south.degree,
        v_degree=c_west.degree,
        u_knots=c_south.knots,
        v_knots=c_west.knots,
        hom_grid=tuple(grid),
    )
    return surf.to_bspline_patch()


@dataclass(frozen=True)
class _FittedQuadResult:
    patch: BSplineSurfacePatch
    status: UntrimStatus
    position_error: float
    normal_angle: float
    jacobian_lower: float
    condition_number: float
    reason: str


def _fallback_corner_patch(
    source_patch: AbstractSurfacePatch, quad: _QuadCandidate, /
) -> BSplineSurfacePatch:
    p00 = eval_surface_patch_host(source_patch, quad.sides[0].start_uv)[0]
    p10 = eval_surface_patch_host(source_patch, quad.sides[0].end_uv)[0]
    p01 = eval_surface_patch_host(source_patch, quad.sides[2].start_uv)[0]
    p11 = eval_surface_patch_host(source_patch, quad.sides[2].end_uv)[0]
    return BSplineSurfacePatch(
        np.asarray(((p00, p01), (p10, p11)), dtype=np.float64),
        np.ones((2, 2), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        1,
        1,
    )


def _fit_exact_fast_path_quad(
    quad: _QuadCandidate,
    policy: UntrimPolicy,
    unification_converged: bool,
    /,
) -> _FittedQuadResult:
    if quad.exact_surface is None:
        raise RuntimeError("Fast-path quad is missing exact_surface.")
    patch = quad.exact_surface.to_bspline_patch()
    if quad.has_degenerate_edge:
        jac_lo, reg_ok, reg_reason = 0.0, True, ""
    elif policy.enforce_regularity:
        reg_ok, jac_lo, reg_reason = certify_surface_regularity(patch)
    else:
        _, jac_lo, _ = certify_surface_regularity(patch)
        reg_ok, reg_reason = True, ""
    if not unification_converged:
        return _FittedQuadResult(
            patch=patch,
            status="refused",
            position_error=0.0,
            normal_angle=0.0,
            jacobian_lower=jac_lo,
            condition_number=1.0,
            reason="Edge refinement unification exceeded max_edge_refinement_rounds.",
        )
    if not reg_ok:
        return _FittedQuadResult(
            patch=patch,
            status="refused",
            position_error=0.0,
            normal_angle=0.0,
            jacobian_lower=jac_lo,
            condition_number=1.0,
            reason=reg_reason or "Exact patch failed surface regularity check.",
        )
    return _FittedQuadResult(
        patch=patch,
        status="exact",
        position_error=0.0,
        normal_angle=0.0,
        jacobian_lower=jac_lo,
        condition_number=1.0,
        reason="",
    )


def _fit_curved_coons_quad(
    source_patch: AbstractSurfacePatch,
    quad: _QuadCandidate,
    curves: Sequence[_ExactCurve],
    policy: UntrimPolicy,
    unification_converged: bool,
    /,
) -> _FittedQuadResult:
    from ._coons_reparam import _certify_coons_patch, _coons_fit_rational_surface

    c_s, c_e, c_n, c_w = curves[0], curves[1], curves[2], curves[3]
    side_chains = (
        quad.sides[0].pcurve_chain,
        quad.sides[1].pcurve_chain,
        quad.sides[2].pcurve_chain,
        quad.sides[3].pcurve_chain,
    )
    corners = (
        quad.sides[0].start_uv,
        quad.sides[0].end_uv,
        quad.sides[2].start_uv,
        quad.sides[2].end_uv,
    )
    fit = _coons_fit_rational_surface(
        source_patch,
        side_chains,
        corners,
        (
            _exact_curve_to_bspline(c_s),
            _exact_curve_to_bspline(c_e),
            _exact_curve_to_bspline(c_n),
            _exact_curve_to_bspline(c_w),
        ),
        regularization=policy.regularization,
        tikhonov_lambda=policy.tikhonov_lambda,
        max_spans=policy.approximation.max_spans,
    )
    if fit is None:
        fallback = _planar_exact_coons_surface(c_s, c_e, c_n, c_w)
        if fallback is None:
            fallback = _fallback_corner_patch(source_patch, quad)
        return _FittedQuadResult(
            patch=fallback,
            status="refused",
            position_error=float("inf"),
            normal_angle=float("inf"),
            jacobian_lower=0.0,
            condition_number=float("inf"),
            reason="Rational Greville collocation failed or exceeded conditioning/weight bounds.",
        )

    cert = _certify_coons_patch(
        fit.patch,
        source_patch,
        quad.parent_orient,
        side_chains,
        corners,
        policy.approximation,
        enforce_regularity=policy.enforce_regularity,
        require_positive_orientation=True,
    )
    if not unification_converged:
        return _FittedQuadResult(
            patch=fit.patch,
            status="refused",
            position_error=cert.position_bound,
            normal_angle=cert.angular_bound,
            jacobian_lower=cert.jacobian_lower_bound,
            condition_number=fit.condition_number,
            reason="Edge refinement unification exceeded max_edge_refinement_rounds.",
        )
    if not cert.certified:
        return _FittedQuadResult(
            patch=fit.patch,
            status="refused",
            position_error=cert.position_bound,
            normal_angle=cert.angular_bound,
            jacobian_lower=cert.jacobian_lower_bound,
            condition_number=fit.condition_number,
            reason=cert.reason
            or "Untrimmed patch exceeded approximation policy tolerances.",
        )
    return _FittedQuadResult(
        patch=fit.patch,
        status="certified",
        position_error=cert.position_bound,
        normal_angle=cert.angular_bound,
        jacobian_lower=cert.jacobian_lower_bound,
        condition_number=fit.condition_number,
        reason="",
    )


def _fit_and_certify_quad(
    model: BRepModel,
    quad: _QuadCandidate,
    policy: UntrimPolicy,
    unification_converged: bool,
    /,
) -> _FittedQuadResult:
    """Convert/fit one conforming quad candidate and certify against ``policy``."""
    source_patch = model.patches[quad.face_index]
    if quad.refusal_reason:
        return _FittedQuadResult(
            patch=_fallback_corner_patch(source_patch, quad),
            status="refused",
            position_error=float("inf"),
            normal_angle=float("inf"),
            jacobian_lower=0.0,
            condition_number=float("inf"),
            reason=quad.refusal_reason,
        )
    if quad.exact_surface is not None:
        return _fit_exact_fast_path_quad(quad, policy, unification_converged)

    curves = quad.boundary_curves
    if curves is None or len(curves) != 4:
        raise RuntimeError("Quad candidate is missing lifted boundary curves.")
    if isinstance(source_patch, PlanePatch):
        planar_patch = _planar_exact_coons_surface(
            curves[0], curves[1], curves[2], curves[3]
        )
        if planar_patch is not None:
            reg_ok, jac_lo, _ = certify_surface_regularity(planar_patch)
            if reg_ok or not policy.enforce_regularity:
                if not unification_converged:
                    return _FittedQuadResult(
                        patch=planar_patch,
                        status="refused",
                        position_error=0.0,
                        normal_angle=0.0,
                        jacobian_lower=jac_lo,
                        condition_number=1.0,
                        reason="Edge refinement unification exceeded max_edge_refinement_rounds.",
                    )
                return _FittedQuadResult(
                    patch=planar_patch,
                    status="exact",
                    position_error=0.0,
                    normal_angle=0.0,
                    jacobian_lower=jac_lo,
                    condition_number=1.0,
                    reason="",
                )
    return _fit_curved_coons_quad(
        source_patch, quad, curves, policy, unification_converged
    )


# ---------------------------------------------------------------------------
# Homogeneous pool deduplication & adjacency assembly


def _control_point_topological_key(
    q_idx: int,
    quad: _QuadCandidate,
    i: int,
    j: int,
    nu: int,
    nv: int,
    weight_key: int,
    /,
) -> tuple[object, ...]:
    """Deterministic topological key for control point ``(q_idx, i, j)`` (never proximity)."""
    s0, s1, s2, s3 = quad.sides
    if j == 0 and s0.is_degenerate:
        return ("pole", s0.degenerate_vertex, weight_key)
    if i == nu - 1 and s1.is_degenerate:
        return ("pole", s1.degenerate_vertex, weight_key)
    if j == nv - 1 and s2.is_degenerate:
        return ("pole", s2.degenerate_vertex, weight_key)
    if i == 0 and s3.is_degenerate:
        return ("pole", s3.degenerate_vertex, weight_key)

    if i == 0 and j == 0:
        return ("vertex", quad.corner_keys[0])
    if i == nu - 1 and j == 0:
        return ("vertex", quad.corner_keys[1])
    if i == nu - 1 and j == nv - 1:
        return ("vertex", quad.corner_keys[2])
    if i == 0 and j == nv - 1:
        return ("vertex", quad.corner_keys[3])

    if j == 0:
        ekey, direction = s0.canonical_edge_key()
        k = i if direction > 0 else (nu - 1 - i)
        return ("edge", ekey, k)
    if i == nu - 1:
        ekey, direction = s1.canonical_edge_key()
        k = j if direction > 0 else (nv - 1 - j)
        return ("edge", ekey, k)
    if j == nv - 1:
        ekey, direction = s2.canonical_edge_key()
        k = i if direction > 0 else (nu - 1 - i)
        return ("edge", ekey, k)
    if i == 0:
        ekey, direction = s3.canonical_edge_key()
        k = j if direction > 0 else (nv - 1 - j)
        return ("edge", ekey, k)
    return ("interior", q_idx, i, j)


def _assemble_homogeneous_pool(
    quads: Sequence[_QuadCandidate],
    patches: Sequence[BSplineSurfacePatch],
    /,
) -> tuple[
    np.ndarray,
    tuple[np.ndarray, ...],
    bool,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, int], ...],
]:
    """Deduplicate homogeneous control points strictly by topological key."""
    key_to_pool: dict[tuple[object, ...], int] = {}
    pool_rows: list[np.ndarray] = []
    patch_indices: list[np.ndarray] = []
    pole_groups_by_vertex: dict[int, set[int]] = {}
    degenerate_sides: list[tuple[int, int]] = []
    shared_agreement = True

    for q_idx, (quad, patch) in enumerate(zip(quads, patches, strict=True)):
        for s_idx, seg in enumerate(quad.sides):
            if seg.is_degenerate:
                degenerate_sides.append((q_idx, s_idx))
        ctrl = np.asarray(patch.control_points, dtype=np.float64)
        weights = np.asarray(patch.weights, dtype=np.float64)
        nu, nv = ctrl.shape[0], ctrl.shape[1]
        idx_grid = np.empty((nu, nv), dtype=np.int32)
        for i in range(nu):
            for j in range(nv):
                w = float(weights[i, j])
                hom = np.asarray(
                    (ctrl[i, j, 0] * w, ctrl[i, j, 1] * w, ctrl[i, j, 2] * w, w),
                    dtype=np.float64,
                )
                weight_key = int(round(w * 1.0e12))
                key = _control_point_topological_key(
                    q_idx, quad, i, j, nu, nv, weight_key
                )
                existing = key_to_pool.get(key)
                if existing is None:
                    pool_id = len(pool_rows)
                    key_to_pool[key] = pool_id
                    pool_rows.append(hom)
                    idx_grid[i, j] = pool_id
                else:
                    pool_id = existing
                    ref = pool_rows[existing]
                    ref_p = ref[:3] / ref[3]
                    cur_p = ctrl[i, j]
                    scale = max(1.0, float(np.linalg.norm(ref_p)))
                    if float(
                        np.linalg.norm(ref_p - cur_p)
                    ) > _SHARED_POINT_TOL * scale or abs(
                        float(ref[3]) - w
                    ) > _SHARED_POINT_TOL * max(1.0, abs(float(ref[3]))):
                        shared_agreement = False
                    idx_grid[i, j] = existing
                if key[0] == "pole" and isinstance(key[1], int):
                    pole_groups_by_vertex.setdefault(key[1], set()).add(pool_id)
        patch_indices.append(idx_grid)

    pool = (
        np.asarray(pool_rows, dtype=np.float64).reshape((-1, 4))
        if pool_rows
        else np.zeros((0, 4), dtype=np.float64)
    )
    pole_vertex_groups = tuple(
        sorted(
            (tuple(sorted(pids)) for pids in pole_groups_by_vertex.values() if pids),
            key=lambda grp: grp[0],
        )
    )
    return (
        pool,
        tuple(patch_indices),
        shared_agreement,
        pole_vertex_groups,
        tuple(sorted(degenerate_sides)),
    )


def _patch_side_outward_normal(patch: BSplineSurfacePatch, side: int, /) -> np.ndarray:
    """Evaluate unit outward normal ``dS/du x dS/dv`` at midpoint of ``side``."""
    uv_map = (
        np.asarray((0.5, 0.0), dtype=np.float64),
        np.asarray((1.0, 0.5), dtype=np.float64),
        np.asarray((0.5, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.5), dtype=np.float64),
    )
    jac = eval_surface_patch_jacobian_host(patch, uv_map[side])[0]
    cross = np.cross(jac[:, 0], jac[:, 1])
    norm = float(np.linalg.norm(cross))
    if norm <= 1.0e-15:
        return np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    return cross / norm


def _build_adjacencies(
    patches: Sequence[BSplineSurfacePatch],
    shared_pairs: Sequence[tuple[int, int, int, int, int, int]],
    /,
) -> tuple[UntrimmedPatchAdjacency, ...]:
    out: list[UntrimmedPatchAdjacency] = []
    for qL, sL, qR, sR, sign, brep_e in shared_pairs:
        nL = _patch_side_outward_normal(patches[qL], sL)
        nR = _patch_side_outward_normal(patches[qR], sR)
        if float(np.linalg.norm(nL)) <= 0.5 or float(np.linalg.norm(nR)) <= 0.5:
            angle = 0.0
        else:
            dot = max(-1.0, min(1.0, float(np.dot(nL, nR))))
            angle = float(math.acos(dot))
        out.append(
            UntrimmedPatchAdjacency(
                left_patch=qL,
                left_side=sL,
                right_patch=qR,
                right_side=sR,
                orientation_sign=sign,
                shared_edge_index=brep_e,
                dihedral_angle_rad=angle,
            )
        )
    return tuple(out)


def _seed_initial_edge_splits(
    model: BRepModel, rect_infos: dict[int, _RectFaceInfo], /
) -> dict[int, set[Fraction]]:
    """Seed periodic rectangular faces and 1-/2-edge closed loops with quarter/half splits."""
    g = model.geometry
    edge_splits: dict[int, set[Fraction]] = {}
    for info in rect_infos.values():
        if info.periodic_u:
            for side in (info.sides[0], info.sides[2]):
                if not side.is_degenerate:
                    edge_splits.setdefault(side.edge_index, set()).update(
                        (_QUARTER, _HALF, _THREE_QUARTERS)
                    )
        if info.periodic_v:
            for side in (info.sides[1], info.sides[3]):
                if not side.is_degenerate:
                    edge_splits.setdefault(side.edge_index, set()).update(
                        (_QUARTER, _HALF, _THREE_QUARTERS)
                    )
    for face in range(len(model.patches)):
        if face in rect_infos:
            continue
        for loop in g.face_loops[face]:
            nondeg = [ce for ce in loop if g.edge_curves[g.coedge_edges[ce]] >= 0]
            if len(nondeg) == 1:
                edge_splits.setdefault(g.coedge_edges[nondeg[0]], set()).update(
                    (_QUARTER, _HALF, _THREE_QUARTERS)
                )
            elif len(nondeg) == 2:
                for ce in nondeg:
                    edge_splits.setdefault(g.coedge_edges[ce], set()).add(_HALF)
    return edge_splits


def _sync_rect_axis_splits(
    sides: tuple[_RectSideBinding, _RectSideBinding],
    is_periodic: bool,
    edge_splits: dict[int, set[Fraction]],
    /,
) -> None:
    axis_set: set[Fraction] = {_QUARTER, _HALF, _THREE_QUARTERS} if is_periodic else set()
    nondeg = tuple(b for b in sides if not b.is_degenerate)
    for b in nondeg:
        for f in edge_splits.get(b.edge_index, ()):
            axis_set.add(f if b.edge_sense_along_axis > 0 else (_ONE - f))
    if not axis_set:
        return
    for b in nondeg:
        edge_splits.setdefault(b.edge_index, set()).update(
            f if b.edge_sense_along_axis > 0 else (_ONE - f) for f in axis_set
        )


def _propagate_rect_face_splits(
    rect_infos: dict[int, _RectFaceInfo], edge_splits: dict[int, set[Fraction]], /
) -> None:
    """Propagate edge splits across opposite sides of every rectangular fast-path face."""
    for info in rect_infos.values():
        s0, s1, s2, s3 = info.sides
        _sync_rect_axis_splits((s0, s2), info.periodic_u, edge_splits)
        _sync_rect_axis_splits((s1, s3), info.periodic_v, edge_splits)


def _face_covered_splits(
    quads: Sequence[_QuadCandidate], /
) -> dict[int, frozenset[Fraction]]:
    cov: dict[int, set[Fraction]] = {}
    for q in quads:
        for seg in q.sides:
            if seg.edge_ref is not None:
                s_set = cov.setdefault(seg.edge_ref.edge_index, set())
                if _ZERO < seg.edge_ref.f0 < _ONE:
                    s_set.add(seg.edge_ref.f0)
                if _ZERO < seg.edge_ref.f1 < _ONE:
                    s_set.add(seg.edge_ref.f1)
    return {k: frozenset(v) for k, v in cov.items()}


def _splits_match_base_midpoints(
    elements: Sequence[Sequence[_UVSegment]],
    round_splits: dict[int, set[Fraction]],
    /,
) -> bool:
    """True iff every new split on ``elements`` is an exact base-segment midpoint."""
    allowed_by_edge: dict[int, set[Fraction]] = {}
    for elem in elements:
        for seg in elem:
            if seg.edge_ref is None:
                continue
            e_idx = seg.edge_ref.edge_index
            s_set = allowed_by_edge.setdefault(e_idx, set())
            if _ZERO < seg.edge_ref.f0 < _ONE:
                s_set.add(seg.edge_ref.f0)
            if _ZERO < seg.edge_ref.f1 < _ONE:
                s_set.add(seg.edge_ref.f1)
            s_set.add((seg.edge_ref.f0 + seg.edge_ref.f1) / 2)
    return all(
        round_splits.get(e_idx, set()).issubset(allowed)
        for e_idx, allowed in allowed_by_edge.items()
    )


def _is_eligible_trimmed_face(
    model: BRepModel, face: int, rect_infos: dict[int, _RectFaceInfo], /
) -> bool:
    if face in rect_infos:
        return False
    patch = model.patches[face]
    if isinstance(patch, TSplineSurfacePatch) and model.trim_domains[face] is None:
        return False
    if isinstance(patch, OffsetSurface) and patch.analytic_equivalent() is None:
        return False
    return True


def _rebuild_trimmed_face_quads(
    model: BRepModel,
    face: int,
    round_splits: dict[int, set[Fraction]],
    out_splits: dict[int, set[Fraction]],
    base_elements: dict[int, tuple[list[list[_UVSegment]], list[int]]],
    centroid_applied: set[int],
    /,
) -> list[_QuadCandidate]:
    """Rebuild quads for one trimmed face using one synchronized midpoint pass when needed."""
    orient = int(round(float(np.asarray(model.orientation[face], dtype=np.float64))))
    if (
        face in base_elements
        and face not in centroid_applied
        and _splits_match_base_midpoints(base_elements[face][0], round_splits)
    ):
        elems, counter = base_elements[face]
        quad_loops = _conforming_centroid_quad_split(elems, face, counter, out_splits)
        centroid_applied.add(face)
        return [_ccw_quad_loop_to_candidate(face, orient, q) for q in quad_loops]

    centroid_applied.discard(face)
    elems, counter = _decompose_trimmed_face_elements(model, face, round_splits)
    base_elements[face] = (elems, counter)
    if any(len(elem) != 4 for elem in elems):
        quad_loops = _conforming_centroid_quad_split(elems, face, counter, out_splits)
        centroid_applied.add(face)
    else:
        quad_loops = elems
    return [_ccw_quad_loop_to_candidate(face, orient, q) for q in quad_loops]


def _propagate_splits_across_model(
    model: BRepModel,
    rect_infos: dict[int, _RectFaceInfo],
    policy: UntrimPolicy,
    /,
) -> tuple[dict[int, set[Fraction]], dict[int, list[_QuadCandidate]]]:
    """Run synchronized global split propagation until all faces conform without ping-pong."""
    g = model.geometry
    edge_splits = _seed_initial_edge_splits(model, rect_infos)
    eligible_faces = [
        face
        for face in range(len(model.patches))
        if _is_eligible_trimmed_face(model, face, rect_infos)
    ]
    face_edges: dict[int, frozenset[int]] = {
        face: frozenset(
            g.coedge_edges[ce]
            for loop in g.face_loops[face]
            for ce in loop
            if g.edge_curves[g.coedge_edges[ce]] >= 0
        )
        for face in eligible_faces
    }
    base_elements: dict[int, tuple[list[list[_UVSegment]], list[int]]] = {}
    centroid_applied: set[int] = set()
    trimmed_quads: dict[int, list[_QuadCandidate]] = {}
    covered_splits: dict[int, dict[int, frozenset[Fraction]]] = {}

    for _ in range(policy.max_edge_refinement_rounds):
        before = {k: frozenset(v) for k, v in edge_splits.items()}
        _propagate_rect_face_splits(rect_infos, edge_splits)
        round_splits = {k: set(v) for k, v in edge_splits.items()}
        any_rebuilt = False
        for face in eligible_faces:
            needed = face not in trimmed_quads or any(
                not round_splits.get(e_idx, set()).issubset(
                    covered_splits[face].get(e_idx, frozenset())
                )
                for e_idx in face_edges[face]
            )
            if not needed:
                continue
            any_rebuilt = True
            quads_f = _rebuild_trimmed_face_quads(
                model, face, round_splits, edge_splits, base_elements, centroid_applied
            )
            trimmed_quads[face] = quads_f
            covered_splits[face] = _face_covered_splits(quads_f)
        _propagate_rect_face_splits(rect_infos, edge_splits)
        after = {k: frozenset(v) for k, v in edge_splits.items()}
        if after == before and not any_rebuilt:
            break

    return edge_splits, trimmed_quads


def _tspline_face_to_quads(model: BRepModel, face: int, /) -> list[_QuadCandidate]:
    """Convert an untrimmed ``TSplineSurfacePatch`` face into exact Bezier span quads."""
    orient = int(round(float(np.asarray(model.orientation[face], dtype=np.float64))))
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    spans = surface_patch_to_nurbs(
        model.patches[face], bounds, orientation=orient, normalize_domain=True
    )
    quads: list[_QuadCandidate] = []
    for sp_idx, sp in enumerate(spans):
        exact_s = _bspline_surface_to_exact_raw(sp)
        p00 = np.asarray((0.0, 0.0), dtype=np.float64)
        p10 = np.asarray((1.0, 0.0), dtype=np.float64)
        p11 = np.asarray((1.0, 1.0), dtype=np.float64)
        p01 = np.asarray((0.0, 1.0), dtype=np.float64)
        k00: _VertexKey = ("tspline_v", face, sp_idx, 0)
        k10: _VertexKey = ("tspline_v", face, sp_idx, 1)
        k11: _VertexKey = ("tspline_v", face, sp_idx, 2)
        k01: _VertexKey = ("tspline_v", face, sp_idx, 3)
        sides = [
            _UVSegment(
                p00,
                p10,
                k00,
                k10,
                _line_pcurve_chain(p00, p10),
                None,
                (("tspline_e", face, sp_idx, 0), 1),
            ),
            _UVSegment(
                p10,
                p11,
                k10,
                k11,
                _line_pcurve_chain(p10, p11),
                None,
                (("tspline_e", face, sp_idx, 1), 1),
            ),
            _UVSegment(
                p01,
                p11,
                k01,
                k11,
                _line_pcurve_chain(p01, p11),
                None,
                (("tspline_e", face, sp_idx, 2), 1),
            ),
            _UVSegment(
                p00,
                p01,
                k00,
                k01,
                _line_pcurve_chain(p00, p01),
                None,
                (("tspline_e", face, sp_idx, 3), 1),
            ),
        ]
        quads.append(
            _QuadCandidate(
                face_index=face,
                parent_orient=orient,
                sides=sides,
                corner_keys=(k00, k10, k11, k01),
                exact_surface=exact_s,
                is_fast_path=True,
                has_degenerate_edge=False,
            )
        )
    return quads


def _refused_face_quad(model: BRepModel, face: int, reason: str, /) -> _QuadCandidate:
    """Create a single refused placeholder quad preserving diagnostics for ``face``."""
    orient = int(round(float(np.asarray(model.orientation[face], dtype=np.float64))))
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    p00 = np.asarray((float(bounds[0, 0]), float(bounds[0, 1])), dtype=np.float64)
    p10 = np.asarray((float(bounds[1, 0]), float(bounds[0, 1])), dtype=np.float64)
    p11 = np.asarray((float(bounds[1, 0]), float(bounds[1, 1])), dtype=np.float64)
    p01 = np.asarray((float(bounds[0, 0]), float(bounds[1, 1])), dtype=np.float64)
    k00: _VertexKey = ("refused_v", face, 0)
    k10: _VertexKey = ("refused_v", face, 1)
    k11: _VertexKey = ("refused_v", face, 2)
    k01: _VertexKey = ("refused_v", face, 3)
    sides = [
        _UVSegment(
            p00,
            p10,
            k00,
            k10,
            _line_pcurve_chain(p00, p10),
            None,
            (("refused_e", face, 0), 1),
        ),
        _UVSegment(
            p10,
            p11,
            k10,
            k11,
            _line_pcurve_chain(p10, p11),
            None,
            (("refused_e", face, 1), 1),
        ),
        _UVSegment(
            p01,
            p11,
            k01,
            k11,
            _line_pcurve_chain(p01, p11),
            None,
            (("refused_e", face, 2), 1),
        ),
        _UVSegment(
            p00,
            p01,
            k00,
            k01,
            _line_pcurve_chain(p00, p01),
            None,
            (("refused_e", face, 3), 1),
        ),
    ]
    return _QuadCandidate(
        face_index=face,
        parent_orient=orient,
        sides=sides,
        corner_keys=(k00, k10, k11, k01),
        exact_surface=None,
        is_fast_path=False,
        has_degenerate_edge=False,
        refusal_reason=reason,
    )


def _collect_rect_face_breaks(
    info: _RectFaceInfo, edge_splits: dict[int, set[Fraction]], /
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    s0, s1, s2, s3 = info.sides
    u_set: set[Fraction] = {_ZERO, _ONE}
    v_set: set[Fraction] = {_ZERO, _ONE}
    if info.periodic_u:
        u_set.update((_QUARTER, _HALF, _THREE_QUARTERS))
    if info.periodic_v:
        v_set.update((_QUARTER, _HALF, _THREE_QUARTERS))
    for b in (s0, s2):
        if not b.is_degenerate:
            for f in edge_splits.get(b.edge_index, ()):
                if _ZERO < f < _ONE:
                    u_set.add(f if b.edge_sense_along_axis > 0 else (_ONE - f))
    for b in (s1, s3):
        if not b.is_degenerate:
            for f in edge_splits.get(b.edge_index, ()):
                if _ZERO < f < _ONE:
                    v_set.add(f if b.edge_sense_along_axis > 0 else (_ONE - f))
    return tuple(sorted(u_set)), tuple(sorted(v_set))


def _assemble_all_face_quads(
    model: BRepModel,
    rect_infos: dict[int, _RectFaceInfo],
    edge_splits: dict[int, set[Fraction]],
    trimmed_quads: dict[int, list[_QuadCandidate]],
    policy: UntrimPolicy,
    /,
) -> list[_QuadCandidate]:
    all_quads: list[_QuadCandidate] = []
    for face, patch in enumerate(model.patches):
        if isinstance(patch, OffsetSurface) and patch.analytic_equivalent() is None:
            all_quads.append(
                _refused_face_quad(
                    model,
                    face,
                    f"Face {face} uses a non-analytic OffsetSurface without exact NURBS representation.",
                )
            )
            continue
        if face in rect_infos:
            u_breaks, v_breaks = _collect_rect_face_breaks(rect_infos[face], edge_splits)
            face_quads = _split_rectangular_face_to_quads(
                model, rect_infos[face], u_breaks, v_breaks
            )
        elif isinstance(patch, TSplineSurfacePatch) and model.trim_domains[face] is None:
            face_quads = _tspline_face_to_quads(model, face)
        else:
            face_quads = trimmed_quads.get(face, [])

        if len(face_quads) > policy.max_patches_per_face:
            all_quads.append(
                _refused_face_quad(
                    model,
                    face,
                    f"Face {face} decomposed into {len(face_quads)} patches, "
                    f"exceeding max_patches_per_face={policy.max_patches_per_face}.",
                )
            )
        else:
            all_quads.extend(face_quads)
    return all_quads


def _check_solid_sides_closed(
    all_quads: Sequence[_QuadCandidate],
    adjacencies: Sequence[UntrimmedPatchAdjacency],
    is_solid: bool,
    /,
) -> bool:
    if not is_solid:
        return True
    paired_sides = {
        side_ref
        for adj in adjacencies
        for side_ref in (
            (adj.left_patch, adj.left_side),
            (adj.right_patch, adj.right_side),
        )
    }
    return all(
        seg.is_degenerate or (q_idx, s_idx) in paired_sides
        for q_idx, quad in enumerate(all_quads)
        for s_idx, seg in enumerate(quad.sides)
    )


# ---------------------------------------------------------------------------
# Public untrimming entrypoint


@checked
def untrim_brep_model(
    model: BRepModel,
    /,
    *,
    policy: UntrimPolicy | None = None,
) -> UntrimmedBRepAtlas:
    """Convert ``model`` into a certified watertight multi-patch ``UntrimmedBRepAtlas``."""
    model.require_current()
    active_policy = UntrimPolicy() if policy is None else policy
    face_ids = model.face_ids
    is_solid = bool(model.geometry.solid_shells)

    # 1. Identify untrimmed rectangular fast-path faces and propagate splits globally.
    rect_infos = {
        face: info
        for face in range(len(model.patches))
        if (info := _inspect_rectangular_face(model, face)) is not None
    }
    edge_splits, trimmed_quads = _propagate_splits_across_model(
        model, rect_infos, active_policy
    )

    # 2. Assemble per-face quad candidates, lift boundary curves, and unify edge spaces.
    all_quads = _assemble_all_face_quads(
        model, rect_infos, edge_splits, trimmed_quads, active_policy
    )
    edge_curves = _canonical_brep_edge_curves(model, rect_infos)
    _lift_all_quad_boundaries(
        model, [q for q in all_quads if not q.refusal_reason], edge_curves
    )
    shared_pairs = _collect_shared_side_pairs(all_quads)
    unification_ok = _unify_quad_edge_spaces(
        all_quads, shared_pairs, active_policy.max_edge_refinement_rounds
    )

    # 3. Fit & certify each quad patch (preserving reached diagnostics on refusal).
    fitted = [
        _fit_and_certify_quad(model, quad, active_policy, unification_ok)
        for quad in all_quads
    ]
    patches = tuple(item.patch for item in fitted)
    parent_faces = tuple(quad.face_index for quad in all_quads)
    parent_entities = tuple(face_ids[f] for f in parent_faces)
    tags = tuple(model.physical_tags[f] for f in parent_faces)

    # 4. Deduplicate homogeneous control points and record explicit pole metadata.
    pool, pool_indices, shared_agreement, pole_vertex_groups, degenerate_sides = (
        _assemble_homogeneous_pool(all_quads, patches)
    )
    adjacencies = _build_adjacencies(patches, shared_pairs)
    watertight = (
        shared_agreement
        and _check_solid_sides_closed(all_quads, adjacencies, is_solid)
        and all(not q.refusal_reason for q in all_quads)
    )

    pos_bounds = np.asarray([item.position_error for item in fitted], dtype=np.float64)
    ang_bounds = np.asarray([item.normal_angle for item in fitted], dtype=np.float64)
    jac_bounds = np.asarray([item.jacobian_lower for item in fitted], dtype=np.float64)
    cond_nums = np.asarray([item.condition_number for item in fitted], dtype=np.float64)
    statuses = tuple(item.status for item in fitted)
    reasons = tuple(item.reason for item in fitted)
    max_pos = float(np.max(pos_bounds)) if pos_bounds.size > 0 else 0.0
    max_ang = float(np.max(ang_bounds)) if ang_bounds.size > 0 else 0.0

    atlas_id = canonical_fingerprint(
        {
            "kind": "untrimmed-brep-atlas",
            "source_model_id": model.model_id,
            "policy_id": active_policy.policy_id,
            "parent_faces": parent_faces,
            "pool": array_tree_fingerprint(pool),
            "pool_indices": [array_tree_fingerprint(idx) for idx in pool_indices],
            "pole_vertex_groups": pole_vertex_groups,
            "degenerate_sides": degenerate_sides,
            "degrees": [(p.u_degree, p.v_degree) for p in patches],
            "knots": [
                (
                    array_tree_fingerprint(np.asarray(p.u_knots, dtype=np.float64)),
                    array_tree_fingerprint(np.asarray(p.v_knots, dtype=np.float64)),
                )
                for p in patches
            ],
        }
    )

    evidence = UntrimmedBRepEvidence(
        position_error_bounds=pos_bounds,
        normal_angle_bounds=ang_bounds,
        jacobian_lower_bounds=jac_bounds,
        collocation_condition_numbers=cond_nums,
        statuses=statuses,
        reasons=reasons,
        watertight=watertight,
        max_position_error=max_pos,
        max_normal_angle_error=max_ang,
        model_id=model.model_id,
        atlas_id=atlas_id,
    )
    return UntrimmedBRepAtlas(
        homogeneous_pool=pool,
        patches=patches,
        patch_pool_indices=pool_indices,
        parent_face_indices=parent_faces,
        parent_entity_ids=parent_entities,
        physical_tags=tags,
        adjacencies=adjacencies,
        evidence=evidence,
        coordinate_contract=model.coordinate_contract,
        is_solid=is_solid,
        source_model_id=model.model_id,
        atlas_id=atlas_id,
        pole_vertex_groups=pole_vertex_groups,
        degenerate_sides=degenerate_sides,
    )


__all__ = [
    "UntrimPolicy",
    "UntrimRegularizationPolicy",
    "UntrimStatus",
    "UntrimmedBRepAtlas",
    "UntrimmedBRepEvidence",
    "UntrimmedPatchAdjacency",
    "UntrimmedPatchDim",
    "UntrimmedPoolDim",
    "untrim_brep_model",
]
