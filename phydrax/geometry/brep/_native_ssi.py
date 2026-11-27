#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native C++20 complete certified surface-surface intersection integration."""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._meshcore import cad_intersect_surfaces, meshcore_available, NativeSsiResult
from ..._strict import reconstruct_strict, register_strict_reconstruction, StrictModule
from ...interchange._cad import CadCurveFitPolicy
from ...meshing.providers._native_cad_bundle import (
    cad_entity_model,
    CadBundleSupportError,
)
from ...typing import checked
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
    CertifiedApproximationStatus,
)
from ._intersection import (
    CoincidentParameterRegion,
    ParametricIntersectionKind,
    ParametricIntersectionPoint,
    ParametricIntersectionPolicy,
    SurfaceIntersectionResult,
    UnresolvedParameterRegion,
)
from ._intersection_curve import (
    _DisjointOrthogonalCylinderFamily,
    _SingularOrthogonalCylinderFamily,
    IntersectionCurve,
    IntersectionEndpointKind,
    orthogonal_cylinder_family,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._patches import BSplineCurve


register_strict_reconstruction(IntersectionCurve)

_STATUS_COMPLETE = 0
_STATUS_EMPTY = 1
_STATUS_COINCIDENT = 2
_STATUS_UNRESOLVED = 3

_SINGULARITY_ELLIPTIC = 1
_SINGULARITY_HYPERBOLIC = 2
_SINGULARITY_PARABOLIC = 3

type FitPolicy = CadCurveFitPolicy | CertifiedApproximationPolicy


@final
class FittedIntersectionBranch(StrictModule):
    """A certified implicit SSI branch paired with its Tier-2 fitted B-splines."""

    branch: IntersectionCurve
    curve_3d: BSplineCurve
    pcurve_first: BSplineCurve
    pcurve_second: BSplineCurve
    evidence: CertifiedApproximationEvidence = eqx.field(static=True)
    closed: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        branch: IntersectionCurve,
        curve_3d: BSplineCurve,
        pcurve_first: BSplineCurve,
        pcurve_second: BSplineCurve,
        evidence: CertifiedApproximationEvidence,
        closed: bool,
    ) -> None:
        if not isinstance(closed, bool):
            raise TypeError("FittedIntersectionBranch.closed must be a bool.")
        if curve_3d.ambient_dimension != 3:
            raise ValueError("FittedIntersectionBranch.curve_3d must be 3D.")
        if pcurve_first.ambient_dimension != 2 or pcurve_second.ambient_dimension != 2:
            raise ValueError(
                "FittedIntersectionBranch p-curves must have ambient dimension 2."
            )
        self.branch = branch
        self.curve_3d = curve_3d
        self.pcurve_first = pcurve_first
        self.pcurve_second = pcurve_second
        self.evidence = evidence
        self.closed = closed


def _surface_periods(region: SurfaceRegion, /) -> tuple[float, float]:
    periods = region.patch.periods
    return (
        0.0 if periods[0] is None else float(periods[0]),
        0.0 if periods[1] is None else float(periods[1]),
    )


def _validate_positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive; got {value}.")
    return value


def _resolve_step_size(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    step_size: float | None,
    /,
) -> float:
    if step_size is not None:
        if isinstance(step_size, bool) or not isinstance(step_size, (int, float)):
            raise TypeError("step_size must be a positive finite real number or None.")
        scalar = float(step_size)
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"step_size must be finite and positive; got {step_size!r}.")
        return scalar
    extents = np.concatenate(
        (
            np.asarray(first.parameter_box[1] - first.parameter_box[0], dtype=np.float64),
            np.asarray(
                second.parameter_box[1] - second.parameter_box[0], dtype=np.float64
            ),
        )
    )
    min_extent = float(np.min(extents))
    return max(policy.relative_resolution, min(0.12, 0.1 * min_extent))


def _resolve_fit_tolerances(fit_policy: FitPolicy, /) -> tuple[float, float, str]:
    if isinstance(fit_policy, CertifiedApproximationPolicy):
        if fit_policy.mode == "exact_only":
            raise ValueError(
                "Certified SSI spline fitting requires mode='certified_bounded'."
            )
        return (
            fit_policy.position_tolerance,
            fit_policy.angular_tolerance,
            fit_policy.policy_id,
        )
    pos_tol = fit_policy.tolerance
    ang_tol = max(1.0e-4, min(1.0e-1, 100.0 * pos_tol))
    return pos_tol, ang_tol, fit_policy.policy_id


def _restricted_branch_region(
    region: SurfaceRegion,
    starts: np.ndarray,
    ends: np.ndarray,
    offset: int,
    /,
) -> SurfaceRegion:
    points = np.concatenate(
        (starts[:, offset : offset + 2], ends[:, offset : offset + 2]),
        axis=0,
    )
    lo = np.min(points, axis=0)
    hi = np.max(points, axis=0)
    pad = np.maximum(1.0e-9 * (1.0 + np.maximum(np.abs(lo), np.abs(hi))), 1.0e-9)
    lo = lo - pad
    hi = hi + pad
    original = np.asarray(region.parameter_box, dtype=np.float64)
    for local_axis, period in enumerate(region.patch.periods):
        if period is None:
            lo[local_axis] = min(float(original[0, local_axis]), float(lo[local_axis]))
            hi[local_axis] = max(float(original[1, local_axis]), float(hi[local_axis]))
    return SurfaceRegion(region.patch, np.stack((lo, hi)))


def _branch_regions_for_evaluation(
    first: SurfaceRegion,
    second: SurfaceRegion,
    axes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    closed: bool,
    /,
) -> tuple[SurfaceRegion, SurfaceRegion]:
    """Select source regions compatible with IntersectionCurve evaluation dispatch.

    Equal-radius full-period orthogonal cylinders raise in
    ``orthogonal_cylinder_family`` during ``IntersectionCurve.evaluate_coupled``.
    Each open singular branch spans strictly less than one full period, so
    binding it to its enclosing sub-region preserves the exact source patches
    while routing evaluation through the general implicit IFT solver.
    """
    try:
        family = orthogonal_cylinder_family(first, second)
    except (_SingularOrthogonalCylinderFamily, _DisjointOrthogonalCylinderFamily):
        return (
            _restricted_branch_region(first, starts, ends, 0),
            _restricted_branch_region(second, starts, ends, 2),
        )
    if family is not None and (
        not closed or not bool(np.all(axes == 2 * family.small_index))
    ):
        return (
            _restricted_branch_region(first, starts, ends, 0),
            _restricted_branch_region(second, starts, ends, 2),
        )
    return first, second


def _build_branch_nodes(
    axes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    periods: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = axes.shape[0]
    nodes = count + 1
    node_axes = np.empty((nodes,), dtype=np.int32)
    node_axes[:count] = axes
    node_axes[count] = axes[count - 1]
    node_points = np.empty((nodes, 4), dtype=np.float64)
    node_points[:count] = starts
    node_points[count] = ends[count - 1]
    node_values = np.asarray(
        [node_points[i, int(node_axes[i])] for i in range(nodes)],
        dtype=np.float64,
    )
    node_shifts = np.zeros((nodes, 2, 4), dtype=np.int32)
    eps_unit = float(np.finfo(np.float64).eps)
    node_lower = np.empty((nodes, 4), dtype=np.float64)
    node_upper = np.empty((nodes, 4), dtype=np.float64)
    for i in range(nodes):
        point = node_points[i]
        pad = np.maximum(1.0e-12 * (1.0 + np.abs(point)), 64.0 * eps_unit)
        lo = point - pad
        hi = point + pad
        if 0 < i < count:
            delta = ends[i - 1] - point
            for k in range(4):
                if periods[k] > 0.0:
                    node_shifts[i, 0, k] = round(float(delta[k] / periods[k]))
        if i > 0:
            incoming = ends[i - 1] - node_shifts[i, 0] * periods
            lo = np.minimum(lo, np.nextafter(incoming, -np.inf))
            hi = np.maximum(hi, np.nextafter(incoming, np.inf))
        if i < count:
            outgoing = starts[i] - node_shifts[i, 1] * periods
            lo = np.minimum(lo, np.nextafter(outgoing, -np.inf))
            hi = np.maximum(hi, np.nextafter(outgoing, np.inf))
        node_lower[i] = lo
        node_upper[i] = hi
    return node_axes, node_values, node_lower, node_upper, node_shifts


def _endpoint_kinds(
    closed: bool,
    complete: bool,
    start_singularity: int,
    end_singularity: int,
    /,
) -> tuple[IntersectionEndpointKind, IntersectionEndpointKind]:
    if closed:
        return "closed", "closed"
    start_kind: IntersectionEndpointKind = (
        "singular"
        if start_singularity >= 0
        else ("boundary" if complete else "uncertified")
    )
    end_kind: IntersectionEndpointKind = (
        "singular"
        if end_singularity >= 0
        else ("boundary" if complete else "uncertified")
    )
    return start_kind, end_kind


def _reconstruct_native_curve(
    first: SurfaceRegion,
    second: SurfaceRegion,
    branch_row: np.void,
    charts: np.ndarray,
    periods: np.ndarray,
    /,
) -> IntersectionCurve | None:
    chart_offset = int(branch_row["chart_offset"])
    chart_count = int(branch_row["chart_count"])
    if (
        chart_count < 1
        or chart_offset < 0
        or chart_offset + chart_count > charts.shape[0]
    ):
        return None
    slice_charts = charts[chart_offset : chart_offset + chart_count]
    axes = np.asarray(slice_charts["axis"], dtype=np.int32)
    starts = np.asarray(slice_charts["start"], dtype=np.float64)
    ends = np.asarray(slice_charts["end"], dtype=np.float64)
    lowers = np.asarray(slice_charts["lower"], dtype=np.float64)
    uppers = np.asarray(slice_charts["upper"], dtype=np.float64)
    preconditioners = np.asarray(
        slice_charts["preconditioner"], dtype=np.float64
    ).reshape((chart_count, 3, 3))
    contractions = np.asarray(slice_charts["contraction"], dtype=np.float64)
    if (
        np.any((axes < 0) | (axes > 3))
        or not np.all(np.isfinite(starts))
        or not np.all(np.isfinite(ends))
        or not np.all(np.isfinite(lowers))
        or not np.all(np.isfinite(uppers))
        or not np.all(np.isfinite(preconditioners))
        or not np.all(np.isfinite(contractions))
        or np.any(lowers >= uppers)
        or np.any(starts < lowers)
        or np.any(starts > uppers)
        or np.any(ends < lowers)
        or np.any(ends > uppers)
    ):
        return None
    closed = bool(branch_row["closed"])
    complete = bool(branch_row["complete"])
    start_kind, end_kind = _endpoint_kinds(
        closed,
        complete,
        int(branch_row["start_singularity"]),
        int(branch_row["end_singularity"]),
    )
    # Verify SurfacePairSystem accepts both source patches before reconstruction.
    _ = SurfacePairSystem(first.patch, second.patch)
    branch_first, branch_second = _branch_regions_for_evaluation(
        first, second, axes, starts, ends, closed
    )
    node_axes, node_values, node_lower, node_upper, node_shifts = _build_branch_nodes(
        axes, starts, ends, periods
    )
    chart_axes_jnp = jnp.asarray(axes, dtype=jnp.int32)
    chart_start_jnp = jnp.asarray(starts, dtype=jnp.float64)
    chart_end_jnp = jnp.asarray(ends, dtype=jnp.float64)
    chart_lower_jnp = jnp.asarray(lowers, dtype=jnp.float64)
    chart_upper_jnp = jnp.asarray(uppers, dtype=jnp.float64)
    preconditioners_jnp = jnp.asarray(preconditioners, dtype=jnp.float64)
    contractions_jnp = jnp.asarray(contractions, dtype=jnp.float64)
    node_axes_jnp = jnp.asarray(node_axes, dtype=jnp.int32)
    node_values_jnp = jnp.asarray(node_values, dtype=jnp.float64)
    node_lower_jnp = jnp.asarray(node_lower, dtype=jnp.float64)
    node_upper_jnp = jnp.asarray(node_upper, dtype=jnp.float64)
    node_shifts_jnp = jnp.asarray(node_shifts, dtype=jnp.int32)
    fully_certified = bool(complete and np.all(contractions < 1.0))
    branch_id = canonical_fingerprint(
        {
            "kind": "source-defined-intersection-branch",
            "first": branch_first.identity_payload(),
            "second": branch_second.identity_payload(),
            "chart_axes": array_tree_fingerprint(chart_axes_jnp),
            "chart_start": array_tree_fingerprint(chart_start_jnp),
            "chart_end": array_tree_fingerprint(chart_end_jnp),
            "chart_lower": array_tree_fingerprint(chart_lower_jnp),
            "chart_upper": array_tree_fingerprint(chart_upper_jnp),
            "node_axes": array_tree_fingerprint(node_axes_jnp),
            "node_values": array_tree_fingerprint(node_values_jnp),
            "node_lower": array_tree_fingerprint(node_lower_jnp),
            "node_upper": array_tree_fingerprint(node_upper_jnp),
            "node_period_shifts": array_tree_fingerprint(node_shifts_jnp),
            "closed": closed,
            "endpoints": (start_kind, end_kind),
        }
    )
    return reconstruct_strict(
        IntersectionCurve,
        {
            "first": branch_first,
            "second": branch_second,
            "chart_axes": chart_axes_jnp,
            "chart_start": chart_start_jnp,
            "chart_end": chart_end_jnp,
            "chart_lower": chart_lower_jnp,
            "chart_upper": chart_upper_jnp,
            "preconditioners": preconditioners_jnp,
            "contractions": contractions_jnp,
            "node_axes": node_axes_jnp,
            "node_values": node_values_jnp,
            "node_lower": node_lower_jnp,
            "node_upper": node_upper_jnp,
            "node_period_shifts": node_shifts_jnp,
            "closed": closed,
            "start_kind": start_kind,
            "end_kind": end_kind,
            "branch_id": branch_id,
            "_fully_certified": fully_certified,
        },
    )


def _convert_singularities(
    first: SurfaceRegion,
    second: SurfaceRegion,
    native: NativeSsiResult,
    /,
) -> tuple[list[ParametricIntersectionPoint], list[UnresolvedParameterRegion]]:
    points: list[ParametricIntersectionPoint] = []
    unresolved: list[UnresolvedParameterRegion] = []
    branches = native.branches
    for index in range(native.singularities.shape[0]):
        row = native.singularities[index]
        raw_kind = int(row["kind"])
        certified = bool(row["certified"])
        q = np.asarray(row["q"], dtype=np.float64)
        xyz = np.asarray(row["point"], dtype=np.float64)
        eps = np.maximum(1.0e-9 * (1.0 + np.abs(q)), 1.0e-9)
        lo = q - eps
        hi = q + eps
        if not certified or raw_kind not in (
            _SINGULARITY_ELLIPTIC,
            _SINGULARITY_HYPERBOLIC,
            _SINGULARITY_PARABOLIC,
        ):
            if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                unresolved.append(UnresolvedParameterRegion(lo, hi, "singular"))
            continue
        incident = sum(
            int(int(branches[b]["start_singularity"]) == index)
            + int(int(branches[b]["end_singularity"]) == index)
            for b in range(branches.shape[0])
        )
        if raw_kind == _SINGULARITY_ELLIPTIC:
            kind: ParametricIntersectionKind = "tangent_point"
            branch_count = 0
        elif raw_kind == _SINGULARITY_HYPERBOLIC:
            kind = "singular_point"
            branch_count = incident if incident > 0 else 4
        else:
            kind = "tangent_curve"
            branch_count = incident if incident > 0 else 2
        p1 = np.asarray(
            first.patch.evaluate(jnp.asarray(q[:2], dtype=jnp.float64)),
            dtype=np.float64,
        )
        p2 = np.asarray(
            second.patch.evaluate(jnp.asarray(q[2:], dtype=jnp.float64)),
            dtype=np.float64,
        )
        raw_gap = float(np.linalg.norm(p1 - p2))
        gap_bound = raw_gap if math.isfinite(raw_gap) and raw_gap >= 0.0 else 0.0
        points.append(
            ParametricIntersectionPoint(
                kind=kind,
                certificate="tangency-krawczyk",
                parameters=q,
                parameter_lower=lo,
                parameter_upper=hi,
                point=xyz,
                gap_bound=gap_bound,
                condition_estimate=math.inf,
                branch_count=branch_count,
            )
        )
    return points, unresolved


def _minimum_jacobian_lower_bound(
    preconditioners: np.ndarray, contractions: np.ndarray, /
) -> float:
    """Rigorous lower bound on inf_{||v||_inf=1} ||J_free v||_inf from Krawczyk data."""
    if contractions.size == 0 or np.any(contractions >= 1.0):
        return 0.0
    inf_norms = np.max(np.sum(np.abs(preconditioners), axis=2), axis=1)
    if np.any(~np.isfinite(inf_norms)) or np.any(inf_norms <= 0.0):
        return 0.0
    margins = (1.0 - contractions) / inf_norms
    lower = float(np.min(margins))
    return lower if math.isfinite(lower) and lower > 0.0 else 0.0


def _invoke_native_ssi(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
    *,
    policy: ParametricIntersectionPolicy,
    fit_splines: bool,
    fit_position_tolerance: float,
    fit_angular_tolerance: float,
    step_size: float | None,
    max_steps: int,
    max_depth: int,
    max_boxes: int,
    parallelism: int | None,
) -> NativeSsiResult | None:
    if not meshcore_available():
        return None
    _validate_positive_int(max_steps, "max_steps")
    _validate_positive_int(max_depth, "max_depth")
    _validate_positive_int(max_boxes, "max_boxes")
    if parallelism is not None:
        _validate_positive_int(parallelism, "parallelism")
    try:
        model = cad_entity_model((first.patch, second.patch), (), ())
    except (CadBundleSupportError, ValueError, TypeError):
        return None
    if model.surface_nodes.shape[0] < 2:
        return None
    resolved_step = _resolve_step_size(first, second, policy, step_size)
    p1 = _surface_periods(first)
    p2 = _surface_periods(second)
    return cad_intersect_surfaces(
        model,
        int(model.surface_nodes[0]),
        first.lower,
        first.upper,
        p1,
        int(model.surface_nodes[1]),
        second.lower,
        second.upper,
        p2,
        step_size=resolved_step,
        max_steps=max_steps,
        max_depth=max_depth,
        max_boxes=max_boxes,
        fit_splines=fit_splines,
        fit_position_tolerance=fit_position_tolerance,
        fit_angular_tolerance=fit_angular_tolerance,
        parallelism=parallelism,
    )


def _native_result_to_surface_intersection(
    first: SurfaceRegion,
    second: SurfaceRegion,
    native: NativeSsiResult,
    /,
) -> SurfaceIntersectionResult:
    b1_lo, b1_hi = first.lower, first.upper
    b2_lo, b2_hi = second.lower, second.upper
    if native.status == _STATUS_EMPTY:
        return SurfaceIntersectionResult()
    if native.status == _STATUS_COINCIDENT:
        residual = float(native.overlap_max_residual_upper)
        if math.isfinite(residual):
            coincident = CoincidentParameterRegion(
                cell_lower=np.asarray(
                    [[b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]]], dtype=np.float64
                ),
                cell_upper=np.asarray(
                    [[b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]]], dtype=np.float64
                ),
                partial=np.asarray([False], dtype=np.bool_),
                distance_bound=max(0.0, residual),
            )
            return SurfaceIntersectionResult(coincident=(coincident,))
        return SurfaceIntersectionResult(
            unresolved=(
                UnresolvedParameterRegion(
                    np.asarray([*b1_lo, *b2_lo], dtype=np.float64),
                    np.asarray([*b1_hi, *b2_hi], dtype=np.float64),
                    "continuation",
                ),
            )
        )
    periods = np.asarray(
        (*_surface_periods(first), *_surface_periods(second)),
        dtype=np.float64,
    )
    curves: list[IntersectionCurve] = []
    unresolved: list[UnresolvedParameterRegion] = []
    for index in range(native.branches.shape[0]):
        curve = _reconstruct_native_curve(
            first, second, native.branches[index], native.charts, periods
        )
        if curve is None:
            unresolved.append(
                UnresolvedParameterRegion(
                    np.asarray([*b1_lo, *b2_lo], dtype=np.float64),
                    np.asarray([*b1_hi, *b2_hi], dtype=np.float64),
                    "continuation",
                )
            )
        else:
            curves.append(curve)
    points, singular_unresolved = _convert_singularities(first, second, native)
    unresolved.extend(singular_unresolved)
    for index in range(native.unresolved.shape[0]):
        row = native.unresolved[index]
        unresolved.append(
            UnresolvedParameterRegion(
                np.asarray(row["lo"], dtype=np.float64),
                np.asarray(row["hi"], dtype=np.float64),
                "continuation",
            )
        )
    if native.status == _STATUS_UNRESOLVED and not unresolved:
        unresolved.append(
            UnresolvedParameterRegion(
                np.asarray([*b1_lo, *b2_lo], dtype=np.float64),
                np.asarray([*b1_hi, *b2_hi], dtype=np.float64),
                "continuation",
            )
        )
    return SurfaceIntersectionResult(
        curves=curves,
        points=points,
        unresolved=unresolved,
    )


@checked
def intersect_surfaces_native(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
    *,
    policy: ParametricIntersectionPolicy | None = None,
    fit_policy: FitPolicy | None = None,
    step_size: float | None = None,
    max_steps: int = 4096,
    max_depth: int = 14,
    max_boxes: int = 4096,
    parallelism: int | None = None,
) -> SurfaceIntersectionResult | None:
    """Intersect two surface regions using the native C++20 certified SSI engine.

    Returns ``None`` when meshcore is unavailable or either surface cannot be
    lowered to a native geometry bundle so callers can fall back cleanly.
    """
    selected = ParametricIntersectionPolicy() if policy is None else policy
    if fit_policy is None:
        fit_splines = False
        fit_pos_tol = 1.0e-6
        fit_ang_tol = 1.0e-4
    else:
        fit_splines = True
        fit_pos_tol, fit_ang_tol, _ = _resolve_fit_tolerances(fit_policy)
    native = _invoke_native_ssi(
        first,
        second,
        policy=selected,
        fit_splines=fit_splines,
        fit_position_tolerance=fit_pos_tol,
        fit_angular_tolerance=fit_ang_tol,
        step_size=step_size,
        max_steps=max_steps,
        max_depth=max_depth,
        max_boxes=max_boxes,
        parallelism=parallelism,
    )
    if native is None:
        return None
    return _native_result_to_surface_intersection(first, second, native)


def _branch_is_parabolic(branch_row: np.void, singularities: np.ndarray, /) -> bool:
    for field_name in ("start_singularity", "end_singularity"):
        sing_index = int(branch_row[field_name])
        if (
            0 <= sing_index < singularities.shape[0]
            and int(singularities[sing_index]["kind"]) == _SINGULARITY_PARABOLIC
        ):
            return True
    return False


def _build_fitted_branch(
    first: SurfaceRegion,
    second: SurfaceRegion,
    curve: IntersectionCurve,
    branch_row: np.void,
    native: NativeSsiResult,
    source_revisions: tuple[str, str],
    policy_id: str,
    fit_pos_tol: float,
    fit_ang_tol: float,
    /,
) -> FittedIntersectionBranch:
    if not bool(branch_row["has_fitted"]):
        raise ValueError(
            "Native SSI branch did not emit a fitted B-spline approximation."
        )
    degree = int(branch_row["fitted_degree"])
    knot_offset = int(branch_row["knot_offset"])
    knot_count = int(branch_row["knot_count"])
    ctrl_offset = int(branch_row["ctrl_offset"])
    ctrl_count = int(branch_row["ctrl_count"])
    knots = np.asarray(
        native.knots[knot_offset : knot_offset + knot_count], dtype=np.float64
    )
    ctrl_3d = np.asarray(
        native.ctrl_3d[ctrl_offset : ctrl_offset + ctrl_count], dtype=np.float64
    )
    ctrl_uv1 = np.asarray(
        native.ctrl_uv1[ctrl_offset : ctrl_offset + ctrl_count], dtype=np.float64
    )
    ctrl_uv2 = np.asarray(
        native.ctrl_uv2[ctrl_offset : ctrl_offset + ctrl_count], dtype=np.float64
    )
    weights = np.ones((ctrl_count,), dtype=np.float64)
    curve_3d = BSplineCurve(ctrl_3d, weights, knots, degree)
    pcurve_first = BSplineCurve(ctrl_uv1, weights, knots, degree)
    pcurve_second = BSplineCurve(ctrl_uv2, weights, knots, degree)
    raw_pos = float(branch_row["certified_position_bound"])
    raw_ang = float(branch_row["certified_angular_bound"])
    fitted_ok = (
        bool(branch_row["fitted_certified"])
        and math.isfinite(raw_pos)
        and math.isfinite(raw_ang)
        and raw_pos <= fit_pos_tol
        and raw_ang <= fit_ang_tol
    )
    pos_bound = max(0.0, raw_pos) if math.isfinite(raw_pos) else 0.0
    ang_bound = max(0.0, raw_ang) if math.isfinite(raw_ang) else 0.0
    is_parabolic = _branch_is_parabolic(branch_row, native.singularities)
    jac_lower = (
        0.0
        if is_parabolic
        else _minimum_jacobian_lower_bound(
            np.asarray(curve.preconditioners, dtype=np.float64),
            np.asarray(curve.contractions, dtype=np.float64),
        )
    )
    status: CertifiedApproximationStatus = "certified" if fitted_ok else "unresolved"
    regularity = bool(fitted_ok and not is_parabolic and jac_lower > 0.0)
    target_revision = canonical_fingerprint(
        {
            "kind": "native-ssi-fitted-branch",
            "branch_id": curve.branch_id,
            "curve_3d": array_tree_fingerprint(curve_3d),
            "pcurve_first": array_tree_fingerprint(pcurve_first),
            "pcurve_second": array_tree_fingerprint(pcurve_second),
        }
    )
    evidence = CertifiedApproximationEvidence(
        status=status,
        operation="native-ssi-spline-fit",
        source_revisions=source_revisions,
        target_revision=target_revision,
        policy_id=policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=None,
        minimum_jacobian_lower_bound=jac_lower,
        regularity_certified=regularity,
        non_self_intersection_certified=bool(fitted_ok and curve.fully_certified),
        differentiable_fixed_topology=bool(fitted_ok and not is_parabolic),
        reason=(
            ""
            if fitted_ok
            else "Native SSI spline fit did not certify within policy tolerances."
        ),
    )
    return FittedIntersectionBranch(
        branch=curve,
        curve_3d=curve_3d,
        pcurve_first=pcurve_first,
        pcurve_second=pcurve_second,
        evidence=evidence,
        closed=curve.closed,
    )


@checked
def fit_intersection_branches(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
    *,
    fit_policy: FitPolicy,
    policy: ParametricIntersectionPolicy | None = None,
    step_size: float | None = None,
    max_steps: int = 4096,
    max_depth: int = 14,
    max_boxes: int = 4096,
    parallelism: int | None = None,
) -> tuple[FittedIntersectionBranch, ...]:
    """Compute certified Tier-2 B-spline approximations for every native SSI branch."""
    selected = ParametricIntersectionPolicy() if policy is None else policy
    fit_pos_tol, fit_ang_tol, policy_id = _resolve_fit_tolerances(fit_policy)
    native = _invoke_native_ssi(
        first,
        second,
        policy=selected,
        fit_splines=True,
        fit_position_tolerance=fit_pos_tol,
        fit_angular_tolerance=fit_ang_tol,
        step_size=step_size,
        max_steps=max_steps,
        max_depth=max_depth,
        max_boxes=max_boxes,
        parallelism=parallelism,
    )
    if native is None:
        raise ValueError(
            "Native SSI spline fitting requires meshcore support for both surface patches."
        )
    if native.status in (_STATUS_EMPTY, _STATUS_COINCIDENT):
        return ()
    periods = np.asarray(
        (*_surface_periods(first), *_surface_periods(second)),
        dtype=np.float64,
    )
    source_revisions = (
        canonical_fingerprint(first.identity_payload()),
        canonical_fingerprint(second.identity_payload()),
    )
    fitted_branches: list[FittedIntersectionBranch] = []
    for index in range(native.branches.shape[0]):
        branch_row = native.branches[index]
        curve = _reconstruct_native_curve(
            first, second, branch_row, native.charts, periods
        )
        if curve is None:
            raise ValueError(
                "Native SSI returned an invalid branch chart atlas during spline fitting."
            )
        fitted_branches.append(
            _build_fitted_branch(
                first,
                second,
                curve,
                branch_row,
                native,
                source_revisions,
                policy_id,
                fit_pos_tol,
                fit_ang_tol,
            )
        )
    return tuple(fitted_branches)


__all__ = [
    "FitPolicy",
    "FittedIntersectionBranch",
    "fit_intersection_branches",
    "intersect_surfaces_native",
]
