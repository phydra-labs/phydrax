#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Differentiable NURBS patch splitting and exact per-span surface quadrature.

Provides:
- ``prepare_nurbs_patch_split`` / ``PreparedNURBSPatchSplit``: precomputed 1D Boehm
  knot-insertion & subspan extraction matrices ``T_u, T_v`` applied purely through
  ``phydrax.ein.contract`` for machine-precision exact, JAX-differentiable subdivision.
- ``prepare_nurbs_quadrature`` / ``NURBSQuadraturePlan`` / ``NURBSQuadratureState``:
  per-knot-span Gauss-Legendre (via ``BSplineGrid.quadrature``) or composite midpoint
  surface quadrature with fused basis-derivative contractions, body-outward normals,
  divergence-theorem enclosed volume, native ``phydrax.linalg`` shape-operator
  curvatures, and ``ImmersedMarkerQuadraturePlan`` interoperability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation import BSplineGrid
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import parse
from .._immersed_markers import ImmersedMarkerQuadraturePlan
from ._bspline_ops import bspline_basis_derivs
from ._patches import BSplineSurfacePatch
from ._untrim import UntrimmedBRepAtlas


if TYPE_CHECKING:
    from ._differentiable import _RealizedBSplineSurfacePatch


QuadratureRuleKind: TypeAlias = Literal["gauss_legendre", "midpoint"]
PatchSplitStrategy: TypeAlias = Literal["uniform", "knot_span", "area_balanced"]

_KNOT_TOL = 1.0e-13
_SMALL_SOLVE_2X2 = SmallLinearSolvePlan(2)


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    scalar = int(value)
    if scalar < 1:
        raise ValueError(f"{name} must be at least one.")
    return scalar


# ---------------------------------------------------------------------------
# Exact 1D Boehm knot-insertion & subspan extraction linear operators


def _boehm_single_insertion_matrix(
    knots: np.ndarray, degree: int, n_ctrl: int, u_ins: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(matrix (n+1, n), new_knots)`` for inserting ``u_ins`` once."""
    # Find largest index k such that knots[k] <= u_ins < knots[k + 1] (or right clamp)
    k = int(np.searchsorted(knots, u_ins, side="right")) - 1
    k = min(max(k, degree), n_ctrl - 1)
    mat = np.zeros((n_ctrl + 1, n_ctrl), dtype=np.float64)
    for i in range(n_ctrl + 1):
        if i <= k - degree:
            mat[i, i] = 1.0
        elif i >= k + 1:
            mat[i, i - 1] = 1.0
        else:
            denom = float(knots[i + degree] - knots[i])
            alpha = 0.0 if denom <= 0.0 else (u_ins - float(knots[i])) / denom
            mat[i, i - 1] = 1.0 - alpha
            mat[i, i] = alpha
    new_knots = np.insert(knots, k + 1, u_ins)
    return mat, new_knots


def _knot_multiplicity_host(knots: np.ndarray, u: float, /) -> int:
    return int(np.count_nonzero(np.abs(knots - u) <= _KNOT_TOL))


def _boehm_subinterval_matrix_1d(
    knots: np.ndarray,
    degree: int,
    a: float,
    b: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Boehm extraction matrix ``T (n_child, n_parent)`` & normalized ``[0, 1]`` knots."""
    cur_knots = np.asarray(knots, dtype=np.float64).copy()
    n_orig = cur_knots.size - degree - 1
    dom_lo = float(cur_knots[degree])
    dom_hi = float(cur_knots[n_orig])
    if not (
        math.isfinite(a)
        and math.isfinite(b)
        and dom_lo - _KNOT_TOL <= a < b <= dom_hi + _KNOT_TOL
    ):
        raise ValueError(
            "Subinterval bounds must lie strictly inside the active knot domain."
        )
    a_clamped = max(dom_lo, min(dom_hi, float(a)))
    b_clamped = max(dom_lo, min(dom_hi, float(b)))
    if not (b_clamped > a_clamped + _KNOT_TOL):
        raise ValueError(
            "Subinterval bounds collapse to a degenerate parameter span after clamping."
        )

    mat = np.eye(n_orig, dtype=np.float64)
    n_cur = n_orig

    # Insert left endpoint a to multiplicity degree if interior or unclamped.
    left_unclamped = not bool(
        np.all(np.abs(cur_knots[: degree + 1] - dom_lo) <= _KNOT_TOL)
    )
    need_left = a_clamped > dom_lo + _KNOT_TOL or left_unclamped
    if need_left:
        mult_a = _knot_multiplicity_host(cur_knots, a_clamped)
        for _ in range(max(0, degree - mult_a)):
            step, cur_knots = _boehm_single_insertion_matrix(
                cur_knots, degree, n_cur, a_clamped
            )
            mat = step @ mat
            n_cur += 1

    # Insert right endpoint b to multiplicity degree if interior or unclamped.
    right_unclamped = not bool(
        np.all(np.abs(cur_knots[n_cur : n_cur + degree + 1] - dom_hi) <= _KNOT_TOL)
    )
    need_right = b_clamped < dom_hi - _KNOT_TOL or right_unclamped
    if need_right:
        mult_b = _knot_multiplicity_host(cur_knots, b_clamped)
        for _ in range(max(0, degree - mult_b)):
            step, cur_knots = _boehm_single_insertion_matrix(
                cur_knots, degree, n_cur, b_clamped
            )
            mat = step @ mat
            n_cur += 1

    # Slice the active control points and clamped knot vector for [a_clamped, b_clamped].
    if need_left:
        hits_a = np.flatnonzero(np.abs(cur_knots - a_clamped) <= _KNOT_TOL)
        start_ctrl = int(hits_a[0]) + hits_a.size - degree - 1
    else:
        start_ctrl = 0

    if need_right:
        hits_b = np.flatnonzero(np.abs(cur_knots - b_clamped) <= _KNOT_TOL)
        stop_ctrl = int(hits_b[0])
    else:
        stop_ctrl = n_cur

    sub_mat = np.ascontiguousarray(mat[start_ctrl:stop_ctrl, :], dtype=np.float64)
    inner_knots = cur_knots[start_ctrl + degree + 1 : stop_ctrl]
    raw_child_knots = np.concatenate(
        (
            np.full((degree + 1,), a_clamped, dtype=np.float64),
            inner_knots,
            np.full((degree + 1,), b_clamped, dtype=np.float64),
        )
    )
    span = b_clamped - a_clamped
    norm_knots = (raw_child_knots - a_clamped) / span
    norm_knots[: degree + 1] = 0.0
    norm_knots[-(degree + 1) :] = 1.0
    return sub_mat, norm_knots


# ---------------------------------------------------------------------------
# Prepared differentiable NURBS patch splitting


@final
class PreparedNURBSPatchSplit(StrictModule, NonTrainableState):
    """Precomputed exact 1D Boehm extraction matrices for differentiable NURBS subdivision."""

    parent_patch_indices: tuple[int, ...] = eqx.field(static=True)
    child_u_degrees: tuple[int, ...] = eqx.field(static=True)
    child_v_degrees: tuple[int, ...] = eqx.field(static=True)
    child_u_knots: tuple[Array, ...]
    child_v_knots: tuple[Array, ...]
    matrices_u: tuple[Array, ...]
    matrices_v: tuple[Array, ...]
    parent_pool_indices: tuple[Array, ...] | None
    parent_u_bounds: tuple[tuple[float, float], ...] = eqx.field(static=True)
    parent_v_bounds: tuple[tuple[float, float], ...] = eqx.field(static=True)
    num_parents: int = eqx.field(static=True)
    strategy: PatchSplitStrategy = eqx.field(static=True)
    split_id: str = eqx.field(static=True)

    @property
    def num_children(self) -> int:
        return len(self.parent_patch_indices)

    def apply_homogeneous(self, homogeneous_pool: ArrayLike, /) -> tuple[Array, ...]:
        """Compute exact child homogeneous control nets ``(nu_c, nv_c, 4)`` in pure JAX."""
        if self.parent_pool_indices is None:
            raise ValueError(
                "apply_homogeneous requires a PreparedNURBSPatchSplit prepared from an UntrimmedBRepAtlas."
            )
        pool = jnp.asarray(homogeneous_pool, dtype=jnp.float64)
        if pool.ndim != 2 or pool.shape[1] != 4:
            raise ValueError("homogeneous_pool must have shape (num_pool_points, 4).")
        pool = eqx.error_if(
            pool,
            jnp.any(~jnp.isfinite(pool)) | jnp.any(pool[:, 3] <= 0.0),
            "homogeneous_pool weights must be finite and strictly positive.",
        )
        children: list[Array] = []
        for parent_idx, mat_u, mat_v in zip(
            self.parent_patch_indices,
            self.matrices_u,
            self.matrices_v,
            strict=True,
        ):
            parent_hom = pool[self.parent_pool_indices[parent_idx]]
            children.append(contract("iu,jv,uvk->ijk", mat_u, mat_v, parent_hom))
        return tuple(children)

    def apply_patches(
        self,
        patches: Sequence[BSplineSurfacePatch | _RealizedBSplineSurfacePatch],
        /,
    ) -> tuple[_RealizedBSplineSurfacePatch, ...]:
        """Apply exact subdivision to parent patches, returning JAX-differentiable child patches."""
        from ._differentiable import _RealizedBSplineSurfacePatch

        if len(patches) != self.num_parents:
            raise ValueError(
                f"Expected {self.num_parents} parent patches; got {len(patches)}."
            )
        parent_homs: list[Array] = []
        for patch in patches:
            ctrl = jnp.asarray(patch.control_points, dtype=jnp.float64)
            w = jnp.asarray(patch.weights, dtype=jnp.float64)
            w = eqx.error_if(
                w,
                jnp.any(~jnp.isfinite(w)) | jnp.any(w <= 0.0),
                "Patch weights must be finite and strictly positive.",
            )
            parent_homs.append(
                jnp.concatenate((ctrl * w[..., None], w[..., None]), axis=-1)
            )

        out: list[_RealizedBSplineSurfacePatch] = []
        for parent_idx, mat_u, mat_v, uk, vk, ud, vd in zip(
            self.parent_patch_indices,
            self.matrices_u,
            self.matrices_v,
            self.child_u_knots,
            self.child_v_knots,
            self.child_u_degrees,
            self.child_v_degrees,
            strict=True,
        ):
            child_hom = contract("iu,jv,uvk->ijk", mat_u, mat_v, parent_homs[parent_idx])
            child_w = child_hom[..., 3]
            child_ctrl = child_hom[..., :3] / child_w[..., None]
            out.append(
                _RealizedBSplineSurfacePatch(
                    child_ctrl,
                    child_w,
                    uk,
                    vk,
                    ud,
                    vd,
                    parameter_domain=((0.0, 0.0), (1.0, 1.0)),
                )
            )
        return tuple(out)


def _unique_breakpoints(knots: np.ndarray, degree: int, /) -> np.ndarray:
    n_ctrl = knots.size - degree - 1
    active = knots[degree : n_ctrl + 1]
    bps: list[float] = [float(active[0])]
    for val in active[1:]:
        fval = float(val)
        if fval - bps[-1] > _KNOT_TOL:
            bps.append(fval)
    return np.asarray(bps, dtype=np.float64)


def _estimate_subpatch_area_and_lengths(
    patch: BSplineSurfacePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
) -> tuple[float, float, float]:
    """Quick 3x3 Gauss-Legendre estimate of ``(area, u_arc_length, v_arc_length)``."""
    ref_nodes = np.asarray((-math.sqrt(0.6), 0.0, math.sqrt(0.6)), dtype=np.float64)
    ref_weights = np.asarray((5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0), dtype=np.float64)
    us = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * ref_nodes
    vs = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * ref_nodes
    wu = 0.5 * (u1 - u0) * ref_weights
    wv = 0.5 * (v1 - v0) * ref_weights

    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    hom = np.concatenate((ctrl * w[..., None], w[..., None]), axis=-1)
    uk = np.asarray(patch.u_knots, dtype=np.float64)
    vk = np.asarray(patch.v_knots, dtype=np.float64)
    nu, nv = ctrl.shape[0], ctrl.shape[1]

    b0u, b1u = _basis_deriv_matrices_host(uk, patch.u_degree, nu, us, max_order=1)[:2]
    b0v, b1v = _basis_deriv_matrices_host(vk, patch.v_degree, nv, vs, max_order=1)[:2]

    def _bi_eval(bu: np.ndarray, bv: np.ndarray) -> np.ndarray:
        # bu: (qa, nu), bv: (qb, nv), hom: (nu, nv, 4) -> (qa, qb, 4)
        tmp = (bu @ hom.reshape((nu, nv * 4))).reshape((bu.shape[0], nv, 4))
        return np.swapaxes(
            (bv @ np.swapaxes(tmp, 0, 1).reshape((nv, bu.shape[0] * 4))).reshape(
                (bv.shape[0], bu.shape[0], 4)
            ),
            0,
            1,
        )

    a = _bi_eval(b0u, b0v)
    au = _bi_eval(b1u, b0v)
    av = _bi_eval(b0u, b1v)
    ww = a[..., 3:4]
    s = a[..., :3] / ww
    su = (au[..., :3] - au[..., 3:4] * s) / ww
    sv = (av[..., :3] - av[..., 3:4] * s) / ww
    jac = np.linalg.norm(np.cross(su, sv), axis=-1)
    area = float(np.sum(wu[:, None] * wv[None, :] * jac))
    u_len = float(np.mean(np.sum(wu[:, None] * np.linalg.norm(su, axis=-1), axis=0)))
    v_len = float(np.mean(np.sum(wv[None, :] * np.linalg.norm(sv, axis=-1), axis=1)))
    return area, u_len, v_len


def _patch_active_domain(
    patch: BSplineSurfacePatch, /
) -> tuple[float, float, float, float]:
    uk = np.asarray(patch.u_knots, dtype=np.float64)
    vk = np.asarray(patch.v_knots, dtype=np.float64)
    return (
        float(uk[patch.u_degree]),
        float(uk[patch.control_points.shape[0]]),
        float(vk[patch.v_degree]),
        float(vk[patch.control_points.shape[1]]),
    )


def _plan_uniform_boxes(
    patches: Sequence[BSplineSurfacePatch],
    splits_u: int,
    splits_v: int,
    target_patches: int | None,
    /,
) -> list[tuple[int, float, float, float, float]]:
    su, sv = splits_u, splits_v
    if target_patches is not None and len(patches) > 0:
        per_parent = max(1, math.ceil(target_patches / len(patches)))
        su = max(1, math.isqrt(per_parent))
        sv = max(1, math.ceil(per_parent / su))
    boxes: list[tuple[int, float, float, float, float]] = []
    for p_idx, patch in enumerate(patches):
        u_lo, u_hi, v_lo, v_hi = _patch_active_domain(patch)
        u_edges = np.linspace(u_lo, u_hi, su + 1, dtype=np.float64)
        v_edges = np.linspace(v_lo, v_hi, sv + 1, dtype=np.float64)
        for iu in range(su):
            for iv in range(sv):
                boxes.append(
                    (
                        p_idx,
                        float(u_edges[iu]),
                        float(u_edges[iu + 1]),
                        float(v_edges[iv]),
                        float(v_edges[iv + 1]),
                    )
                )
    return boxes


def _plan_knot_span_boxes(
    patches: Sequence[BSplineSurfacePatch], /
) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    for p_idx, patch in enumerate(patches):
        u_bps = _unique_breakpoints(
            np.asarray(patch.u_knots, dtype=np.float64), patch.u_degree
        )
        v_bps = _unique_breakpoints(
            np.asarray(patch.v_knots, dtype=np.float64), patch.v_degree
        )
        for iu in range(u_bps.size - 1):
            for iv in range(v_bps.size - 1):
                boxes.append(
                    (
                        p_idx,
                        float(u_bps[iu]),
                        float(u_bps[iu + 1]),
                        float(v_bps[iv]),
                        float(v_bps[iv + 1]),
                    )
                )
    return boxes


def _subdivide_boxes_area_balanced(
    patches: Sequence[BSplineSurfacePatch],
    initial_boxes: Sequence[tuple[int, float, float, float, float]],
    target_count: int,
    /,
) -> list[tuple[int, float, float, float, float]]:
    """Greedily bisect largest-area boxes with cached area/arc-length estimates."""
    if not initial_boxes or len(initial_boxes) >= target_count:
        return list(initial_boxes)
    work: list[tuple[float, float, float, int, float, float, float, float]] = [
        (
            *_estimate_subpatch_area_and_lengths(patches[p], u0, u1, v0, v1),
            p,
            u0,
            u1,
            v0,
            v1,
        )
        for p, u0, u1, v0, v1 in initial_boxes
    ]
    while len(work) < target_count:
        best_idx = max(range(len(work)), key=lambda i: (work[i][0], -i))
        _, u_len, v_len, p, u0, u1, v0, v1 = work.pop(best_idx)
        if u_len >= v_len:
            um = 0.5 * (u0 + u1)
            c1 = (p, u0, um, v0, v1)
            c2 = (p, um, u1, v0, v1)
        else:
            vm = 0.5 * (v0 + v1)
            c1 = (p, u0, u1, v0, vm)
            c2 = (p, u0, u1, vm, v1)
        a1, ul1, vl1 = _estimate_subpatch_area_and_lengths(patches[p], *c1[1:])
        a2, ul2, vl2 = _estimate_subpatch_area_and_lengths(patches[p], *c2[1:])
        work.insert(best_idx, (a2, ul2, vl2, *c2))
        work.insert(best_idx, (a1, ul1, vl1, *c1))
    return [(p, u0, u1, v0, v1) for _, _, _, p, u0, u1, v0, v1 in work]


def _plan_split_boxes(
    patches: Sequence[BSplineSurfacePatch],
    strategy: PatchSplitStrategy,
    splits_u: int,
    splits_v: int,
    target_patches: int | None,
    /,
) -> list[tuple[int, float, float, float, float]]:
    """Compute ``(parent_idx, u0, u1, v0, v1)`` boxes according to ``strategy``."""
    match strategy:
        case "uniform":
            return _plan_uniform_boxes(patches, splits_u, splits_v, target_patches)
        case "knot_span":
            boxes = _plan_knot_span_boxes(patches)
            if target_patches is not None and boxes:
                return _subdivide_boxes_area_balanced(patches, boxes, target_patches)
            return boxes
        case "area_balanced":
            desired = (
                target_patches
                if target_patches is not None
                else max(len(patches), len(patches) * splits_u * splits_v)
            )
            initial = [
                (p_idx, *_patch_active_domain(patch))
                for p_idx, patch in enumerate(patches)
            ]
            return _subdivide_boxes_area_balanced(patches, initial, desired)
        case _:
            assert_never(strategy)


def prepare_nurbs_patch_split(
    source: UntrimmedBRepAtlas | Sequence[BSplineSurfacePatch],
    /,
    *,
    splits_u: int = 2,
    splits_v: int = 2,
    strategy: PatchSplitStrategy = "uniform",
    target_patches: int | None = None,
) -> PreparedNURBSPatchSplit:
    """Precompute exact 1D Boehm subdivision matrices for differentiable NURBS splitting."""
    parsed_strategy = parse(strategy, PatchSplitStrategy, "strategy")
    su = _positive_int(splits_u, "splits_u")
    sv = _positive_int(splits_v, "splits_v")
    target = (
        None
        if target_patches is None
        else _positive_int(target_patches, "target_patches")
    )

    if isinstance(source, UntrimmedBRepAtlas):
        patches = source.patches
        pool_indices: tuple[Array, ...] | None = source.patch_pool_indices
    else:
        patches = tuple(source)
        if any(not isinstance(p, BSplineSurfacePatch) for p in patches):
            raise TypeError(
                "prepare_nurbs_patch_split requires an UntrimmedBRepAtlas or sequence of BSplineSurfacePatch."
            )
        pool_indices = None

    boxes = _plan_split_boxes(patches, parsed_strategy, su, sv, target)
    parent_indices: list[int] = []
    child_u_degs: list[int] = []
    child_v_degs: list[int] = []
    child_u_knots: list[Array] = []
    child_v_knots: list[Array] = []
    mats_u: list[Array] = []
    mats_v: list[Array] = []
    u_bounds: list[tuple[float, float]] = []
    v_bounds: list[tuple[float, float]] = []

    for p_idx, u0, u1, v0, v1 in boxes:
        patch = patches[p_idx]
        t_u, k_u = _boehm_subinterval_matrix_1d(
            np.asarray(patch.u_knots, dtype=np.float64), patch.u_degree, u0, u1
        )
        t_v, k_v = _boehm_subinterval_matrix_1d(
            np.asarray(patch.v_knots, dtype=np.float64), patch.v_degree, v0, v1
        )
        parent_indices.append(p_idx)
        child_u_degs.append(patch.u_degree)
        child_v_degs.append(patch.v_degree)
        child_u_knots.append(jnp.asarray(k_u, dtype=jnp.float64))
        child_v_knots.append(jnp.asarray(k_v, dtype=jnp.float64))
        mats_u.append(jnp.asarray(t_u, dtype=jnp.float64))
        mats_v.append(jnp.asarray(t_v, dtype=jnp.float64))
        u_bounds.append((u0, u1))
        v_bounds.append((v0, v1))

    split_id = canonical_fingerprint(
        {
            "kind": "prepared-nurbs-patch-split",
            "strategy": parsed_strategy,
            "num_parents": len(patches),
            "parent_indices": parent_indices,
            "child_u_degrees": child_u_degs,
            "child_v_degrees": child_v_degs,
            "u_bounds": u_bounds,
            "v_bounds": v_bounds,
            "operators": array_tree_fingerprint(
                (
                    tuple(child_u_knots),
                    tuple(child_v_knots),
                    tuple(mats_u),
                    tuple(mats_v),
                )
            ),
        }
    )
    return PreparedNURBSPatchSplit(
        parent_patch_indices=tuple(parent_indices),
        child_u_degrees=tuple(child_u_degs),
        child_v_degrees=tuple(child_v_degs),
        child_u_knots=tuple(child_u_knots),
        child_v_knots=tuple(child_v_knots),
        matrices_u=tuple(mats_u),
        matrices_v=tuple(mats_v),
        parent_pool_indices=pool_indices,
        parent_u_bounds=tuple(u_bounds),
        parent_v_bounds=tuple(v_bounds),
        num_parents=len(patches),
        strategy=parsed_strategy,
        split_id=split_id,
    )


# ---------------------------------------------------------------------------
# Differentiable NURBS surface quadrature


def _basis_deriv_matrices_host(
    knots: np.ndarray,
    degree: int,
    n_ctrl: int,
    params: np.ndarray,
    /,
    *,
    max_order: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(B0, B1, B2)`` each of shape ``(len(params), n_ctrl)`` on host."""
    q = params.size
    b0 = np.zeros((q, n_ctrl), dtype=np.float64)
    b1 = np.zeros((q, n_ctrl), dtype=np.float64)
    b2 = np.zeros((q, n_ctrl), dtype=np.float64)
    order = min(max_order, degree)
    for row_idx in range(q):
        ders = bspline_basis_derivs(knots, degree, n_ctrl, float(params[row_idx]), order)
        b0[row_idx, :] = ders[0, :]
        if order >= 1:
            b1[row_idx, :] = ders[1, :]
        if order >= 2:
            b2[row_idx, :] = ders[2, :]
    return b0, b1, b2


def _axis_quadrature_1d(
    knots: np.ndarray,
    degree: int,
    rule: QuadratureRuleKind,
    order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly interior 1D quadrature ``(nodes, weights)`` over positive knot spans."""
    grid = BSplineGrid(knots, degree)
    match rule:
        case "gauss_legendre":
            nodes_j, weights_j = grid.quadrature(max(1, 2 * order - 1))
            return np.asarray(nodes_j, dtype=np.float64), np.asarray(
                weights_j, dtype=np.float64
            )
        case "midpoint":
            bps = np.asarray(grid.breakpoints, dtype=np.float64)
            nodes_list: list[float] = []
            weights_list: list[float] = []
            for lo, hi in zip(bps[:-1], bps[1:], strict=True):
                width = float(hi - lo)
                step = width / float(order)
                for k in range(order):
                    nodes_list.append(float(lo) + (float(k) + 0.5) * step)
                    weights_list.append(step)
            return np.asarray(nodes_list, dtype=np.float64), np.asarray(
                weights_list, dtype=np.float64
            )
        case _:
            assert_never(rule)


@final
class NURBSQuadratureState(StrictModule, NonTrainableState):
    """Differentiable surface quadrature evaluation with areas, volume, and curvatures."""

    coordinates: Array
    tangents: Array
    normals: Array
    jacobian: Array
    area_weights: Array
    patch_areas: Array
    patch_centroids: Array
    surface_area: Array
    enclosed_volume: Array
    minimum_jacobian: Array
    finite: Array
    mean_curvature: Array | None = None
    gaussian_curvature: Array | None = None
    max_principal_curvature: Array | None = None


def _evaluate_patch_quadrature(
    hom: Array,
    b0_u: Array,
    b1_u: Array,
    b2_u: Array,
    b0_v: Array,
    b1_v: Array,
    b2_v: Array,
    ref_w: Array,
    compute_curvatures: bool,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array | None,
    Array | None,
    Array | None,
    Array | None,
]:
    """Fused single-contraction JAX evaluation of surface, frame, and optional curvatures."""
    a = contract("au,bv,uvk->abk", b0_u, b0_v, hom)
    au = contract("au,bv,uvk->abk", b1_u, b0_v, hom)
    av = contract("au,bv,uvk->abk", b0_u, b1_v, hom)
    w = a[..., 3:4]
    w = eqx.error_if(
        w,
        jnp.any(~jnp.isfinite(w)) | jnp.any(w <= 0.0),
        "NURBS surface denominator weight must be finite and strictly positive.",
    )
    coords = a[..., :3] / w
    su = (au[..., :3] - au[..., 3:4] * coords) / w
    sv = (av[..., :3] - av[..., 3:4] * coords) / w
    cross = jnp.cross(su, sv)
    # Safe double-where guards keep jax.grad finite at zero-Jacobian degenerate points.
    cross_sq = jnp.sum(cross * cross, axis=-1)
    pos_cross = cross_sq > 0.0
    jac = jnp.where(pos_cross, jnp.sqrt(jnp.where(pos_cross, cross_sq, 1.0)), 0.0)
    safe_jac = jnp.where(pos_cross, jac, 1.0)
    normals = jnp.where(pos_cross[..., None], cross / safe_jac[..., None], 0.0)

    q_count = coords.shape[0] * coords.shape[1]
    coords_f = coords.reshape((q_count, 3))
    tangents_f = jnp.stack((su, sv), axis=-2).reshape((q_count, 2, 3))
    normals_f = normals.reshape((q_count, 3))
    jac_f = jac.reshape((q_count,))
    area_w_f = ref_w.reshape((q_count,)) * jac_f

    if not compute_curvatures:
        return coords_f, tangents_f, normals_f, jac_f, area_w_f, None, None, None, None

    auu = contract("au,bv,uvk->abk", b2_u, b0_v, hom)
    auv = contract("au,bv,uvk->abk", b1_u, b1_v, hom)
    avv = contract("au,bv,uvk->abk", b0_u, b2_v, hom)
    suu = (auu[..., :3] - 2.0 * au[..., 3:4] * su - auu[..., 3:4] * coords) / w
    suv = (
        auv[..., :3] - au[..., 3:4] * sv - av[..., 3:4] * su - auv[..., 3:4] * coords
    ) / w
    svv = (avv[..., :3] - 2.0 * av[..., 3:4] * sv - avv[..., 3:4] * coords) / w

    su_f = su.reshape((q_count, 3))
    sv_f = sv.reshape((q_count, 3))
    suu_f = suu.reshape((q_count, 3))
    suv_f = suv.reshape((q_count, 3))
    svv_f = svv.reshape((q_count, 3))

    e_val = jnp.sum(su_f * su_f, axis=-1)
    f_val = jnp.sum(su_f * sv_f, axis=-1)
    g_val = jnp.sum(sv_f * sv_f, axis=-1)
    l_val = jnp.sum(suu_f * normals_f, axis=-1)
    m_val = jnp.sum(suv_f * normals_f, axis=-1)
    n_val = jnp.sum(svv_f * normals_f, axis=-1)

    i_mat = jnp.stack(
        (jnp.stack((e_val, f_val), axis=-1), jnp.stack((f_val, g_val), axis=-1)),
        axis=-2,
    )
    neg_ii = -jnp.stack(
        (jnp.stack((l_val, m_val), axis=-1), jnp.stack((m_val, n_val), axis=-1)),
        axis=-2,
    )
    work_dtype = hom.dtype
    scale_floor = jnp.asarray(
        1.0e-300 if work_dtype == jnp.float64 else 1.0e-36, dtype=work_dtype
    )
    eg_prod = e_val * g_val
    metric_scale = jnp.maximum(eg_prod, scale_floor)
    det_i = eg_prod - f_val * f_val
    regular = (eg_prod > scale_floor) & (det_i > 1.0e-24 * metric_scale)
    eye2 = jnp.broadcast_to(jnp.eye(2, dtype=work_dtype), (q_count, 2, 2))
    i_safe = jnp.where(regular[:, None, None], i_mat, eye2)
    rhs_safe = jnp.where(regular[:, None, None], neg_ii, jnp.zeros_like(neg_ii))
    # Solve I @ S = -II natively via SmallLinearSolvePlan(2) (no explicit inverse).
    solve_res = solve_small_linear(_SMALL_SOLVE_2X2, i_safe, rhs_safe)
    curv_valid = regular & solve_res.successful
    shape_op = solve_res.value
    mean_k = jnp.where(curv_valid, 0.5 * (shape_op[:, 0, 0] + shape_op[:, 1, 1]), 0.0)
    gauss_k = jnp.where(
        curv_valid,
        shape_op[:, 0, 0] * shape_op[:, 1, 1] - shape_op[:, 0, 1] * shape_op[:, 1, 0],
        0.0,
    )
    disc = mean_k * mean_k - gauss_k
    pos_disc = curv_valid & (disc > 0.0)
    sqrt_disc = jnp.where(pos_disc, jnp.sqrt(jnp.where(pos_disc, disc, 1.0)), 0.0)
    max_k = jnp.where(curv_valid, jnp.abs(mean_k) + sqrt_disc, 0.0)
    return (
        coords_f,
        tangents_f,
        normals_f,
        jac_f,
        area_w_f,
        mean_k,
        gauss_k,
        max_k,
        curv_valid,
    )


@final
class NURBSQuadraturePlan(StrictModule, NonTrainableState):
    """Precomputed per-knot-span surface quadrature over a multi-patch NURBS atlas."""

    chart_indices: Array
    reference_coordinates: Array
    reference_weights: Array
    active_mask: Array
    patch_ids: tuple[str, ...] = eqx.field(static=True)
    rule: QuadratureRuleKind = eqx.field(static=True)
    order: int = eqx.field(static=True)
    b0_u: tuple[Array, ...]
    b1_u: tuple[Array, ...]
    b2_u: tuple[Array, ...]
    b0_v: tuple[Array, ...]
    b1_v: tuple[Array, ...]
    b2_v: tuple[Array, ...]
    patch_ref_weights: tuple[Array, ...]
    plan_id: str = eqx.field(static=True)

    @property
    def num_patches(self) -> int:
        return len(self.patch_ids)

    @property
    def num_points(self) -> int:
        return self.chart_indices.shape[0]

    def to_immersed_marker_plan(
        self, /, *, marker_ids: ArrayLike | None = None
    ) -> ImmersedMarkerQuadraturePlan:
        """Convert this quadrature layout into an ``ImmersedMarkerQuadraturePlan``."""
        ids = (
            jnp.arange(self.num_points, dtype=jnp.int64)
            if marker_ids is None
            else jnp.asarray(marker_ids, dtype=jnp.int64)
        )
        return ImmersedMarkerQuadraturePlan(
            ids,
            self.chart_indices,
            self.reference_coordinates,
            self.reference_weights,
            active_mask=self.active_mask,
        )

    def _collect_patch_homogeneous_grids(
        self,
        source: UntrimmedBRepAtlas
        | Sequence[BSplineSurfacePatch | _RealizedBSplineSurfacePatch],
        homogeneous_pool: ArrayLike | None,
        /,
    ) -> list[Array]:
        from ._differentiable import _RealizedBSplineSurfacePatch

        if isinstance(source, UntrimmedBRepAtlas):
            if source.num_patches != self.num_patches:
                raise ValueError(
                    f"Quadrature plan expects {self.num_patches} patches; "
                    f"atlas has {source.num_patches}."
                )
            pool = (
                source.homogeneous_pool
                if homogeneous_pool is None
                else jnp.asarray(homogeneous_pool, dtype=jnp.float64)
            )
            if pool.shape != source.homogeneous_pool.shape:
                raise ValueError(
                    f"homogeneous_pool must have shape {source.homogeneous_pool.shape}; "
                    f"got {pool.shape}."
                )
            pool = eqx.error_if(
                pool,
                jnp.any(~jnp.isfinite(pool)) | jnp.any(pool[:, 3] <= 0.0),
                "homogeneous_pool weights must be finite and strictly positive.",
            )
            return [pool[idx] for idx in source.patch_pool_indices]

        if homogeneous_pool is not None:
            raise ValueError(
                "homogeneous_pool may only be provided when source is an UntrimmedBRepAtlas."
            )
        patches = tuple(source)
        if len(patches) != self.num_patches:
            raise ValueError(
                f"Quadrature plan expects {self.num_patches} patches; got {len(patches)}."
            )
        patch_homs: list[Array] = []
        for idx, (patch, b0u, b0v) in enumerate(
            zip(patches, self.b0_u, self.b0_v, strict=True)
        ):
            if not isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
                raise TypeError(
                    f"Patch {idx} must be a BSplineSurfacePatch or realized NURBS patch."
                )
            ctrl = jnp.asarray(patch.control_points, dtype=jnp.float64)
            w = jnp.asarray(patch.weights, dtype=jnp.float64)
            expected_grid = (b0u.shape[1], b0v.shape[1])
            if (
                ctrl.ndim != 3
                or ctrl.shape[2] != 3
                or ctrl.shape[:2] != expected_grid
                or w.shape != expected_grid
            ):
                raise ValueError(
                    f"Patch {idx} control grid shape {ctrl.shape[:2]} and weights shape "
                    f"{w.shape} do not match quadrature plan basis grid {expected_grid}."
                )
            w = eqx.error_if(
                w,
                jnp.any(~jnp.isfinite(w)) | jnp.any(w <= 0.0),
                "NURBS patch weights must be finite and strictly positive.",
            )
            patch_homs.append(
                jnp.concatenate((ctrl * w[..., None], w[..., None]), axis=-1)
            )
        return patch_homs

    def evaluate(
        self,
        source: UntrimmedBRepAtlas
        | Sequence[BSplineSurfacePatch | _RealizedBSplineSurfacePatch],
        /,
        *,
        homogeneous_pool: ArrayLike | None = None,
        compute_curvatures: bool = False,
    ) -> NURBSQuadratureState:
        """Evaluate exact surface geometry, area, volume, and optional curvatures in JAX."""
        if not isinstance(compute_curvatures, bool):
            raise TypeError("compute_curvatures must be a boolean.")
        patch_homs = self._collect_patch_homogeneous_grids(source, homogeneous_pool)

        coords_list: list[Array] = []
        tangents_list: list[Array] = []
        normals_list: list[Array] = []
        jac_list: list[Array] = []
        area_w_list: list[Array] = []
        patch_area_list: list[Array] = []
        patch_centroid_list: list[Array] = []
        mean_k_list: list[Array] = []
        gauss_k_list: list[Array] = []
        max_k_list: list[Array] = []
        curv_valid_list: list[Array] = []

        for hom, b0u, b1u, b2u, b0v, b1v, b2v, rw in zip(
            patch_homs,
            self.b0_u,
            self.b1_u,
            self.b2_u,
            self.b0_v,
            self.b1_v,
            self.b2_v,
            self.patch_ref_weights,
            strict=True,
        ):
            c, t, n, j, aw, mk, gk, pk, cv = _evaluate_patch_quadrature(
                hom, b0u, b1u, b2u, b0v, b1v, b2v, rw, compute_curvatures
            )
            coords_list.append(c)
            tangents_list.append(t)
            normals_list.append(n)
            jac_list.append(j)
            area_w_list.append(aw)
            p_area = jnp.sum(aw)
            patch_area_list.append(p_area)
            pos_area = p_area > 0.0
            safe_area = jnp.where(pos_area, p_area, 1.0)
            patch_centroid_list.append(
                jnp.where(pos_area, jnp.sum(aw[:, None] * c, axis=0) / safe_area, 0.0)
            )
            if mk is not None and gk is not None and pk is not None and cv is not None:
                mean_k_list.append(mk)
                gauss_k_list.append(gk)
                max_k_list.append(pk)
                curv_valid_list.append(cv)

        coords = jnp.concatenate(coords_list, axis=0)
        tangents = jnp.concatenate(tangents_list, axis=0)
        normals = jnp.concatenate(normals_list, axis=0)
        jacobian = jnp.concatenate(jac_list, axis=0)
        area_weights = jnp.concatenate(area_w_list, axis=0)
        patch_areas = jnp.stack(patch_area_list, axis=0)
        patch_centroids = jnp.stack(patch_centroid_list, axis=0)
        surface_area = jnp.sum(patch_areas)
        enclosed_volume = (1.0 / 3.0) * jnp.sum(
            area_weights * jnp.sum(coords * normals, axis=-1)
        )
        minimum_jacobian = jnp.min(jacobian)
        finite = (
            jnp.all(jnp.isfinite(coords))
            & jnp.all(jnp.isfinite(normals))
            & jnp.all(jnp.isfinite(jacobian))
            & jnp.isfinite(surface_area)
            & jnp.isfinite(enclosed_volume)
        )
        mean_k_out = jnp.concatenate(mean_k_list, axis=0) if compute_curvatures else None
        gauss_k_out = (
            jnp.concatenate(gauss_k_list, axis=0) if compute_curvatures else None
        )
        max_k_out = jnp.concatenate(max_k_list, axis=0) if compute_curvatures else None
        if mean_k_out is not None and gauss_k_out is not None and max_k_out is not None:
            curv_valid_all = jnp.all(jnp.concatenate(curv_valid_list, axis=0))
            finite = (
                finite
                & curv_valid_all
                & jnp.all(jnp.isfinite(mean_k_out))
                & jnp.all(jnp.isfinite(gauss_k_out))
                & jnp.all(jnp.isfinite(max_k_out))
            )
        return NURBSQuadratureState(
            coordinates=coords,
            tangents=tangents,
            normals=normals,
            jacobian=jacobian,
            area_weights=area_weights,
            patch_areas=patch_areas,
            patch_centroids=patch_centroids,
            surface_area=surface_area,
            enclosed_volume=enclosed_volume,
            minimum_jacobian=minimum_jacobian,
            finite=finite,
            mean_curvature=mean_k_out,
            gaussian_curvature=gauss_k_out,
            max_principal_curvature=max_k_out,
        )


def _extract_patch_specs(
    source: UntrimmedBRepAtlas | PreparedNURBSPatchSplit | Sequence[BSplineSurfacePatch],
    /,
) -> tuple[list[tuple[np.ndarray, int, np.ndarray, int]], tuple[str, ...]]:
    """Extract per-patch ``(u_knots, u_deg, v_knots, v_deg)`` and canonical patch IDs."""
    if isinstance(source, UntrimmedBRepAtlas):
        patches = source.patches
        specs = [
            (
                np.asarray(p.u_knots, dtype=np.float64),
                p.u_degree,
                np.asarray(p.v_knots, dtype=np.float64),
                p.v_degree,
            )
            for p in patches
        ]
        ids = tuple(f"patch_{idx}" for idx in range(len(patches)))
        return specs, ids
    if isinstance(source, PreparedNURBSPatchSplit):
        specs = [
            (
                np.asarray(uk, dtype=np.float64),
                ud,
                np.asarray(vk, dtype=np.float64),
                vd,
            )
            for uk, ud, vk, vd in zip(
                source.child_u_knots,
                source.child_u_degrees,
                source.child_v_knots,
                source.child_v_degrees,
                strict=True,
            )
        ]
        ids = tuple(f"child_{idx}" for idx in range(source.num_children))
        return specs, ids
    patches = tuple(source)
    if not patches or any(not isinstance(p, BSplineSurfacePatch) for p in patches):
        raise TypeError(
            "prepare_nurbs_quadrature requires an UntrimmedBRepAtlas, PreparedNURBSPatchSplit, "
            "or nonempty sequence of BSplineSurfacePatch."
        )
    specs = [
        (
            np.asarray(p.u_knots, dtype=np.float64),
            p.u_degree,
            np.asarray(p.v_knots, dtype=np.float64),
            p.v_degree,
        )
        for p in patches
    ]
    ids = tuple(f"patch_{idx}" for idx in range(len(patches)))
    return specs, ids


def prepare_nurbs_quadrature(
    source: UntrimmedBRepAtlas | PreparedNURBSPatchSplit | Sequence[BSplineSurfacePatch],
    /,
    *,
    rule: QuadratureRuleKind = "gauss_legendre",
    order: int = 4,
    patch_ids: Sequence[str] | None = None,
) -> NURBSQuadraturePlan:
    """Precompute per-knot-span surface quadrature and basis-derivative matrices."""
    parsed_rule = parse(rule, QuadratureRuleKind, "rule")
    q_order = _positive_int(order, "order")
    specs, default_ids = _extract_patch_specs(source)
    if not specs:
        raise ValueError("prepare_nurbs_quadrature requires at least one NURBS patch.")
    ids = default_ids if patch_ids is None else tuple(str(pid) for pid in patch_ids)
    if len(ids) != len(specs) or any(not pid for pid in ids) or len(set(ids)) != len(ids):
        raise ValueError("patch_ids must be nonempty, unique, and match patch count.")

    chart_list: list[np.ndarray] = []
    ref_coord_list: list[np.ndarray] = []
    ref_weight_list: list[np.ndarray] = []
    b0_u_list: list[Array] = []
    b1_u_list: list[Array] = []
    b2_u_list: list[Array] = []
    b0_v_list: list[Array] = []
    b1_v_list: list[Array] = []
    b2_v_list: list[Array] = []
    patch_rw_list: list[Array] = []

    for p_idx, (uk, ud, vk, vd) in enumerate(specs):
        nu = uk.size - ud - 1
        nv = vk.size - vd - 1
        u_lo, u_hi = float(uk[ud]), float(uk[nu])
        v_lo, v_hi = float(vk[vd]), float(vk[nv])
        u_nodes, u_weights = _axis_quadrature_1d(uk, ud, parsed_rule, q_order)
        v_nodes, v_weights = _axis_quadrature_1d(vk, vd, parsed_rule, q_order)
        b0u, b1u, b2u = _basis_deriv_matrices_host(uk, ud, nu, u_nodes, max_order=2)
        b0v, b1v, b2v = _basis_deriv_matrices_host(vk, vd, nv, v_nodes, max_order=2)
        w2d = u_weights[:, None] * v_weights[None, :]
        # Normalized chart reference coordinates in [0, 1]^2 for BoundaryAtlas compatibility.
        u_norm = (u_nodes - u_lo) / (u_hi - u_lo)
        v_norm = (v_nodes - v_lo) / (v_hi - v_lo)
        uu, vv = np.meshgrid(u_norm, v_norm, indexing="ij")
        coords_2d = np.stack((uu.reshape((-1,)), vv.reshape((-1,))), axis=-1)
        # Note: ImmersedMarkerQuadraturePlan scales reference_weights by atlas.jacobian,
        # which already includes (u_hi - u_lo) * (v_hi - v_lo) via BRepBoundaryMap.
        domain_scale = (u_hi - u_lo) * (v_hi - v_lo)
        w2d_norm = (w2d / domain_scale).reshape((-1,))

        chart_list.append(np.full((coords_2d.shape[0],), p_idx, dtype=np.int32))
        ref_coord_list.append(coords_2d)
        ref_weight_list.append(w2d_norm)
        b0_u_list.append(jnp.asarray(b0u, dtype=jnp.float64))
        b1_u_list.append(jnp.asarray(b1u, dtype=jnp.float64))
        b2_u_list.append(jnp.asarray(b2u, dtype=jnp.float64))
        b0_v_list.append(jnp.asarray(b0v, dtype=jnp.float64))
        b1_v_list.append(jnp.asarray(b1v, dtype=jnp.float64))
        b2_v_list.append(jnp.asarray(b2v, dtype=jnp.float64))
        patch_rw_list.append(jnp.asarray(w2d, dtype=jnp.float64))

    charts = np.concatenate(chart_list, axis=0)
    ref_coords = np.concatenate(ref_coord_list, axis=0)
    ref_weights = np.concatenate(ref_weight_list, axis=0)
    active = np.ones((charts.size,), dtype=np.bool_)

    plan_id = canonical_fingerprint(
        {
            "kind": "nurbs-quadrature-plan",
            "rule": parsed_rule,
            "order": q_order,
            "patch_ids": ids,
            "degrees": [(ud, vd) for _, ud, _, vd in specs],
            "knots": array_tree_fingerprint(tuple((uk, vk) for uk, _, vk, _ in specs)),
            "arrays": array_tree_fingerprint((charts, ref_coords, ref_weights, active)),
        }
    )
    return NURBSQuadraturePlan(
        chart_indices=jnp.asarray(charts, dtype=jnp.int32),
        reference_coordinates=jnp.asarray(ref_coords, dtype=jnp.float64),
        reference_weights=jnp.asarray(ref_weights, dtype=jnp.float64),
        active_mask=jnp.asarray(active, dtype=jnp.bool_),
        patch_ids=ids,
        rule=parsed_rule,
        order=q_order,
        b0_u=tuple(b0_u_list),
        b1_u=tuple(b1_u_list),
        b2_u=tuple(b2_u_list),
        b0_v=tuple(b0_v_list),
        b1_v=tuple(b1_v_list),
        b2_v=tuple(b2_v_list),
        patch_ref_weights=tuple(patch_rw_list),
        plan_id=plan_id,
    )


__all__ = [
    "NURBSQuadraturePlan",
    "NURBSQuadratureState",
    "PatchSplitStrategy",
    "PreparedNURBSPatchSplit",
    "QuadratureRuleKind",
    "prepare_nurbs_patch_split",
    "prepare_nurbs_quadrature",
]
