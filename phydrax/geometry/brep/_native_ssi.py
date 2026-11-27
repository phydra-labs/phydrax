#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native C++20 complete certified surface-surface intersection integration."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import cast, final

import equinox as eqx
import numpy as np

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._meshcore import (
    cad_intersect_surfaces,
    CadModel,
    meshcore_available,
    NativeSsiResult,
)
from ..._strict import StrictModule
from ...discretization._exact_algebraic_geometry import coefficient_endpoint
from ...interchange._cad import CadCurveFitPolicy
from ...meshing.providers._native_cad_bundle import (
    _coefficient_sources,
    _computed_coefficient_intervals,
    _NodeBank,
    _ragged,
    cad_entity_model,
    CadBundleSupportError,
)
from ...typing import checked
from .._rational import fraction_down, fraction_up, rational_cross, rational_dot
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
    CertifiedApproximationStatus,
)
from ._intersection import (
    _coaxial_radial_separation,
    _coincident_planes,
    _plane_plane_intersection,
    CoincidentParameterRegion,
    ParametricIntersectionKind,
    ParametricIntersectionPoint,
    ParametricIntersectionPolicy,
    SurfaceIntersectionResult,
    UnresolvedParameterRegion,
)
from ._intersection_curve import (
    _DisjointOrthogonalCylinderFamily,
    _prepare_pair,
    _SingularOrthogonalCylinderFamily,
    IntersectionCurve,
    IntersectionEndpointKind,
    orthogonal_cylinder_family,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._patches import (
    AbstractSurfacePatch,
    BSplineCurve,
    CylinderPatch,
    PlanePatch,
)
from ._trim_helpers import period_scalar_bounds, PeriodOffset


_STATUS_COMPLETE = 0
_STATUS_EMPTY = 1
_STATUS_COINCIDENT = 2
_STATUS_UNRESOLVED = 3

_SINGULARITY_ELLIPTIC = 1
_SINGULARITY_HYPERBOLIC = 2
_SINGULARITY_PARABOLIC = 3

_UNIT = float(np.finfo(np.float64).eps)

type FitPolicy = CadCurveFitPolicy | CertifiedApproximationPolicy


@final
class FittedIntersectionBranch(StrictModule):
    """A certified implicit SSI branch paired with its certified bounded-approximation fitted B-splines."""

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


def _resolve_fit_tolerances(
    approximation_policy: FitPolicy, /
) -> tuple[float, float, str]:
    if isinstance(approximation_policy, CertifiedApproximationPolicy):
        if approximation_policy.mode == "exact_only":
            raise ValueError(
                "Certified SSI spline fitting requires mode='certified_bounded'."
            )
        return (
            approximation_policy.position_tolerance,
            approximation_policy.angular_tolerance,
            approximation_policy.policy_id,
        )
    pos_tol = approximation_policy.tolerance
    ang_tol = max(1.0e-4, min(1.0e-1, 100.0 * pos_tol))
    return pos_tol, ang_tol, approximation_policy.policy_id


def _lower_surfaces_with_bounds(
    first: AbstractSurfacePatch,
    second: AbstractSurfacePatch,
    /,
) -> tuple[CadModel, np.ndarray, np.ndarray]:
    """Lower two patches into a native CadModel alongside exact coefficient enclosures."""
    model = cad_entity_model((first, second), (), ())
    bank = _NodeBank()
    bank.node(first)
    bank.node(second)
    integer_offsets, integers = _ragged(bank.integers, np.int64)
    real_offsets, reals = _ragged(bank.reals, np.float64)
    if (
        not np.array_equal(np.asarray(bank.kinds, dtype=np.int32), model.node_kinds)
        or not np.array_equal(integer_offsets, model.node_integer_offsets)
        or not np.array_equal(integers, model.node_integers)
        or not np.array_equal(real_offsets, model.node_real_offsets)
        or not np.array_equal(reals, model.node_reals)
    ):
        raise ValueError("CAD coefficient provenance does not match the entity model.")
    lower = np.full(reals.shape, -np.inf, dtype=np.float64)
    upper = np.full(reals.shape, np.inf, dtype=np.float64)
    for entity in bank._entities:
        index = bank._memo[id(entity)]
        node_first, node_last = int(real_offsets[index]), int(real_offsets[index + 1])
        computed = _computed_coefficient_intervals(bank, entity, index)
        if computed is not None:
            for node, intervals in computed.items():
                child_first = int(real_offsets[node])
                if len(intervals) != int(real_offsets[node + 1]) - child_first:
                    raise ValueError(
                        "CAD exact coefficient count does not match its native node."
                    )
                for offset, (lo, hi) in enumerate(intervals):
                    lower[child_first + offset] = coefficient_endpoint(
                        lo, upper=False, saturate=True
                    )
                    upper[child_first + offset] = coefficient_endpoint(
                        hi, upper=True, saturate=True
                    )
            continue
        exact = _coefficient_sources(entity, reals[node_first:node_last])
        if exact is None:
            continue
        if len(exact) != node_last - node_first:
            raise ValueError(
                "CAD exact coefficient count does not match its native node."
            )
        for offset, value in enumerate(exact):
            lower[node_first + offset] = coefficient_endpoint(
                value, upper=False, saturate=True
            )
            upper[node_first + offset] = coefficient_endpoint(
                value, upper=True, saturate=True
            )
    lower.setflags(write=False)
    upper.setflags(write=False)
    return model, lower, upper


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
    raw_lo = np.min(points, axis=0)
    raw_hi = np.max(points, axis=0)
    pad = np.maximum(1.0e-9 * (1.0 + np.maximum(np.abs(raw_lo), np.abs(raw_hi))), 1.0e-9)
    lo = raw_lo - pad
    hi = raw_hi + pad
    original = np.asarray(region.parameter_box, dtype=np.float64)
    for local_axis, period in enumerate(region.patch.periods):
        orig_lo = float(original[0, local_axis])
        orig_hi = float(original[1, local_axis])
        if period is None:
            clamped_lo = max(orig_lo, float(lo[local_axis]))
            clamped_hi = min(orig_hi, float(hi[local_axis]))
            if not (clamped_lo < clamped_hi):
                clamped_lo, clamped_hi = orig_lo, orig_hi
            lo[local_axis] = clamped_lo
            hi[local_axis] = clamped_hi
        else:
            period_value = float(period)
            span = float(raw_hi[local_axis] - raw_lo[local_axis])
            if span >= period_value:
                lo[local_axis] = orig_lo
                hi[local_axis] = orig_hi
            elif float(hi[local_axis] - lo[local_axis]) >= period_value:
                safe_pad = 0.25 * (period_value - span)
                lo[local_axis] = float(raw_lo[local_axis]) - safe_pad
                hi[local_axis] = float(raw_hi[local_axis]) + safe_pad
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
    if family is not None:
        return (
            _restricted_branch_region(first, starts, ends, 0),
            _restricted_branch_region(second, starts, ends, 2),
        )
    return first, second


def _refine_single_chart(
    prepared: object,
    pair: SurfacePairSystem,
    axis: int,
    start: np.ndarray,
    end: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    depth: int,
    /,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None:
    from ._intersection_kernel import krawczyk, KrawczykEvaluator

    evaluator = cast(KrawczykEvaluator, prepared)
    witness = krawczyk(
        evaluator,
        lower[None],
        upper[None],
        parameter_axis=axis,
    )
    if bool(witness.certified[0]):
        return [(axis, start, end, lower, upper)]
    if depth >= 4 or not (0.0 <= float(witness.contraction[0]) < 1.0):
        return None
    free = [idx for idx in range(4) if idx != axis]
    mid_axis = 0.5 * (float(start[axis]) + float(end[axis]))
    if not (
        min(float(start[axis]), float(end[axis]))
        < mid_axis
        < max(float(start[axis]), float(end[axis]))
    ):
        return None
    q_mid = 0.5 * (start + end)
    q_mid[axis] = mid_axis
    for _ in range(12):
        val_lo, val_hi = evaluator.value.evaluate(q_mid[None], q_mid[None])
        residual = 0.5 * (val_lo[0] + val_hi[0])
        if not np.all(np.isfinite(residual)):
            return None
        jac = np.asarray(evaluator.point_jacobians(q_mid[None]), dtype=np.float64)[0][
            :, free
        ]
        try:
            step = np.linalg.solve(jac, residual)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        q_mid[free] = np.clip(q_mid[free] - step, lower[free], upper[free])
        if float(np.max(np.abs(step))) <= 1.0e-14 * (1.0 + float(np.max(np.abs(q_mid)))):
            break
    if np.any(q_mid < lower) or np.any(q_mid > upper):
        return None
    sub_results: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for seg_start, seg_end in ((start, q_mid), (q_mid, end)):
        sub_lo = lower.copy()
        sub_hi = upper.copy()
        sub_lo[axis] = min(float(seg_start[axis]), float(seg_end[axis]))
        sub_hi[axis] = max(float(seg_start[axis]), float(seg_end[axis]))
        if not (sub_lo[axis] < sub_hi[axis]):
            return None
        refined = _refine_single_chart(
            prepared, pair, axis, seg_start, seg_end, sub_lo, sub_hi, depth + 1
        )
        if refined is None:
            return None
        sub_results.extend(refined)
    return sub_results


def _refine_charts_for_krawczyk(
    branch_first: SurfaceRegion,
    branch_second: SurfaceRegion,
    axes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    from ._intersection_kernel import krawczyk

    pair = SurfacePairSystem(branch_first.patch, branch_second.patch)
    prepared = _prepare_pair(pair, source_regions=(branch_first, branch_second))
    count = axes.shape[0]
    certified = np.zeros((count,), dtype=np.bool_)
    for axis in range(4):
        mask = axes == axis
        if not np.any(mask):
            continue
        witness = krawczyk(
            prepared,
            lowers[mask],
            uppers[mask],
            parameter_axis=axis,
        )
        certified[mask] = witness.certified
    if bool(np.all(certified)):
        return axes, starts, ends, lowers, uppers
    out_axes: list[int] = []
    out_starts: list[np.ndarray] = []
    out_ends: list[np.ndarray] = []
    out_lowers: list[np.ndarray] = []
    out_uppers: list[np.ndarray] = []
    for index in range(count):
        if bool(certified[index]):
            out_axes.append(int(axes[index]))
            out_starts.append(starts[index])
            out_ends.append(ends[index])
            out_lowers.append(lowers[index])
            out_uppers.append(uppers[index])
            continue
        refined = _refine_single_chart(
            prepared,
            pair,
            int(axes[index]),
            starts[index],
            ends[index],
            lowers[index],
            uppers[index],
            0,
        )
        if refined is None:
            return None
        for ax, st, en, lo, hi in refined:
            out_axes.append(ax)
            out_starts.append(st)
            out_ends.append(en)
            out_lowers.append(lo)
            out_uppers.append(hi)
    return (
        np.asarray(out_axes, dtype=np.int32),
        np.stack(out_starts),
        np.stack(out_ends),
        np.stack(out_lowers),
        np.stack(out_uppers),
    )


def _build_branch_nodes(
    axes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
    periods: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive 4D node root witnesses from certified chart slices and periodic decks."""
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
    node_lower = np.empty((nodes, 4), dtype=np.float64)
    node_upper = np.empty((nodes, 4), dtype=np.float64)
    for i in range(nodes):
        axis = int(node_axes[i])
        val = float(node_values[i])
        point = node_points[i]
        chart_idx = i if i < count else count - 1
        if 0 < i < count:
            delta = ends[i - 1] - point
            for k in range(4):
                if periods[k] > 0.0:
                    node_shifts[i, 0, k] = round(float(delta[k] / periods[k]))
        lo = lowers[chart_idx].copy()
        hi = uppers[chart_idx].copy()
        eps_ax = max(1.0e-14 * (1.0 + abs(val)), 64.0 * _UNIT)
        lo[axis] = val - eps_ax
        hi[axis] = val + eps_ax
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


def _branch_is_parabolic(branch_row: np.void, singularities: np.ndarray, /) -> bool:
    for field_name in ("start_singularity", "end_singularity"):
        sing_index = int(branch_row[field_name])
        if (
            0 <= sing_index < singularities.shape[0]
            and int(singularities[sing_index]["kind"]) == _SINGULARITY_PARABOLIC
        ):
            return True
    return False


def _reconstruct_native_curve(
    first: SurfaceRegion,
    second: SurfaceRegion,
    branch_row: np.void,
    charts: np.ndarray,
    singularities: np.ndarray,
    periods: np.ndarray,
    /,
) -> IntersectionCurve | None:
    """Validate and construct a certified regular IntersectionCurve from native charts."""
    if _branch_is_parabolic(branch_row, singularities):
        return None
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
    contractions = np.asarray(slice_charts["contraction"], dtype=np.float64)
    closed = bool(branch_row["closed"])
    complete = bool(branch_row["complete"])
    if (
        not complete
        or np.any((axes < 0) | (axes > 3))
        or not np.all(np.isfinite(starts))
        or not np.all(np.isfinite(ends))
        or not np.all(np.isfinite(lowers))
        or not np.all(np.isfinite(uppers))
        or not np.all(np.isfinite(contractions))
        or np.any(contractions < 0.0)
        or np.any(contractions >= 1.0)
        or np.any(lowers >= uppers)
        or np.any(starts < lowers)
        or np.any(starts > uppers)
        or np.any(ends < lowers)
        or np.any(ends > uppers)
    ):
        return None
    start_kind, end_kind = _endpoint_kinds(
        closed,
        complete,
        int(branch_row["start_singularity"]),
        int(branch_row["end_singularity"]),
    )
    try:
        branch_first, branch_second = _branch_regions_for_evaluation(
            first, second, axes, starts, ends, closed
        )
        refined = _refine_charts_for_krawczyk(
            branch_first, branch_second, axes, starts, ends, lowers, uppers
        )
        if refined is None:
            return None
        axes, starts, ends, lowers, uppers = refined
        node_axes, node_values, node_lower, node_upper, node_shifts = _build_branch_nodes(
            axes, starts, ends, lowers, uppers, periods
        )
        curve = IntersectionCurve(
            branch_first,
            branch_second,
            chart_axes=axes,
            chart_start=starts,
            chart_end=ends,
            chart_lower=lowers,
            chart_upper=uppers,
            node_axes=node_axes,
            node_values=node_values,
            node_lower=node_lower,
            node_upper=node_upper,
            node_period_shifts=node_shifts,
            closed=closed,
            start_kind=start_kind,
            end_kind=end_kind,
        )
        if closed:
            _ = curve.closure_period_shifts()
    except (ValueError, TypeError, NotImplementedError, np.linalg.LinAlgError):
        return None
    if not curve.fully_certified:
        return None
    return curve


def _convert_singularities(
    first: SurfaceRegion,
    second: SurfaceRegion,
    native: NativeSsiResult,
    /,
) -> tuple[list[ParametricIntersectionPoint], list[UnresolvedParameterRegion]]:
    points: list[ParametricIntersectionPoint] = []
    unresolved: list[UnresolvedParameterRegion] = []
    branches = native.branches
    prepared = None
    if native.singularities.shape[0] > 0:
        try:
            pair = SurfacePairSystem(first.patch, second.patch)
            prepared = _prepare_pair(pair, source_regions=(first, second))
        except (ValueError, TypeError, NotImplementedError):
            prepared = None
    for index in range(native.singularities.shape[0]):
        row = native.singularities[index]
        raw_kind = int(row["kind"])
        certified = bool(row["certified"])
        q = np.asarray(row["q"], dtype=np.float64)
        xyz = np.asarray(row["point"], dtype=np.float64)
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(xyz)):
            b1_lo, b1_hi = first.lower, first.upper
            b2_lo, b2_hi = second.lower, second.upper
            unresolved.append(
                UnresolvedParameterRegion(
                    np.asarray([*b1_lo, *b2_lo], dtype=np.float64),
                    np.asarray([*b1_hi, *b2_hi], dtype=np.float64),
                    "singular",
                )
            )
            continue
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
        gap_bound: float | None = None
        if prepared is not None:
            try:
                val_lo, val_hi = prepared.value.evaluate(lo[None], hi[None])
                if np.all(np.isfinite(val_lo)) and np.all(np.isfinite(val_hi)):
                    mag = np.maximum(np.abs(val_lo[0]), np.abs(val_hi[0]))
                    raw_bound = float(np.linalg.norm(mag))
                    if math.isfinite(raw_bound):
                        gap_bound = float(
                            np.nextafter(raw_bound * (1.0 + 8.0 * _UNIT), np.inf)
                        )
            except (ValueError, TypeError, NotImplementedError, ArithmeticError):
                gap_bound = None
        if gap_bound is None or not math.isfinite(gap_bound):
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
    if (
        contractions.size == 0
        or np.any(contractions < 0.0)
        or np.any(contractions >= 1.0)
    ):
        return 0.0
    inf_norms = np.max(np.sum(np.abs(preconditioners), axis=2), axis=1)
    if np.any(~np.isfinite(inf_norms)) or np.any(inf_norms <= 0.0):
        return 0.0
    margins = (1.0 - contractions) / inf_norms
    lower = float(np.min(margins))
    return lower if math.isfinite(lower) and lower > 0.0 else 0.0


def _clip_affine_1d(
    lo1: Fraction,
    hi1: Fraction,
    lo2: Fraction,
    hi2: Fraction,
    slope: Fraction,
    offset: Fraction,
    /,
) -> tuple[Fraction, Fraction, Fraction, Fraction] | None:
    """Clip ``x1 in [lo1, hi1]`` with ``x2 = slope * x1 + offset in [lo2, hi2]``."""
    if slope == 0:
        return None
    inv_a = (lo2 - offset) / slope
    inv_b = (hi2 - offset) / slope
    c1_lo = max(lo1, min(inv_a, inv_b))
    c1_hi = min(hi1, max(inv_a, inv_b))
    if c1_lo > c1_hi:
        return None
    y_a = slope * c1_lo + offset
    y_b = slope * c1_hi + offset
    c2_lo = max(lo2, min(y_a, y_b))
    c2_hi = min(hi2, max(y_a, y_b))
    return c1_lo, c1_hi, c2_lo, c2_hi


def _exact_coaxial_cylinder_overlap(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
) -> tuple[CoincidentParameterRegion | None, bool]:
    """Certify exact clipped overlap or disjointness of coaxial CylinderPatch regions."""
    a, b = first.patch, second.patch
    if not isinstance(a, CylinderPatch) or not isinstance(b, CylinderPatch):
        return None, False
    for patch in (a, b):
        values = (
            *patch.origin_exact,
            *patch.axis_exact,
            *patch.first_axis_exact,
            *patch.second_axis_exact,
            patch.radius_exact,
        )
        if not all(isinstance(v, Fraction) for v in values):
            return None, False
        ax = cast(tuple[Fraction, ...], patch.axis_exact)
        f1 = cast(tuple[Fraction, ...], patch.first_axis_exact)
        f2 = cast(tuple[Fraction, ...], patch.second_axis_exact)
        if (
            rational_dot(ax, ax) != 1
            or rational_dot(f1, f1) != 1
            or rational_dot(f2, f2) != 1
            or rational_dot(ax, f1) != 0
            or rational_dot(ax, f2) != 0
            or rational_dot(f1, f2) != 0
        ):
            return None, False
    a_origin = cast(tuple[Fraction, ...], a.origin_exact)
    b_origin = cast(tuple[Fraction, ...], b.origin_exact)
    a_axis = cast(tuple[Fraction, ...], a.axis_exact)
    b_axis = cast(tuple[Fraction, ...], b.axis_exact)
    a_f1 = cast(tuple[Fraction, ...], a.first_axis_exact)
    a_f2 = cast(tuple[Fraction, ...], a.second_axis_exact)
    b_f1 = cast(tuple[Fraction, ...], b.first_axis_exact)
    b_f2 = cast(tuple[Fraction, ...], b.second_axis_exact)
    delta_origin = tuple(a_origin[i] - b_origin[i] for i in range(3))
    if any(rational_cross(a_axis, b_axis)) or any(rational_cross(delta_origin, a_axis)):
        return None, False
    if a.radius_exact != b.radius_exact:
        return None, True
    s_v = rational_dot(a_axis, b_axis)
    if s_v not in (Fraction(1), Fraction(-1)):
        return None, False
    dv = rational_dot(delta_origin, b_axis)
    b1_lo, b1_hi = first.lower, first.upper
    b2_lo, b2_hi = second.lower, second.upper
    axial = _clip_affine_1d(
        Fraction.from_float(b1_lo[1]),
        Fraction.from_float(b1_hi[1]),
        Fraction.from_float(b2_lo[1]),
        Fraction.from_float(b2_hi[1]),
        s_v,
        dv,
    )
    if axial is None:
        return None, True
    v1_lo, v1_hi, v2_lo, v2_hi = axial
    if not (v1_lo < v1_hi and v2_lo < v2_hi):
        return None, False
    c1 = rational_dot(a_f1, b_f1)
    s1 = rational_dot(a_f1, b_f2)
    c2 = rational_dot(a_f2, b_f1)
    s2 = rational_dot(a_f2, b_f2)
    s_u = c1 * s2 - s1 * c2
    if s_u not in (Fraction(1), Fraction(-1)):
        return None, False
    quarter_map: dict[tuple[Fraction, Fraction], int] = {
        (Fraction(1), Fraction(0)): 0,
        (Fraction(0), Fraction(1)): 1,
        (Fraction(-1), Fraction(0)): 2,
        (Fraction(0), Fraction(-1)): 3,
    }
    quarter = quarter_map.get((c1, s1))
    if quarter is None:
        return None, False
    u1_lo_f = Fraction.from_float(b1_lo[0])
    u1_hi_f = Fraction.from_float(b1_hi[0])
    u2_lo_f = Fraction.from_float(b2_lo[0])
    u2_hi_f = Fraction.from_float(b2_hi[0])
    cell_lowers: list[list[float]] = []
    cell_uppers: list[list[float]] = []
    max_phase_err = 0.0
    for turn in range(-2, 3):
        total_quarters = Fraction(quarter, 4) + Fraction(turn)
        if total_quarters == 0:
            phi_lo = Fraction(0)
            phi_hi = Fraction(0)
        else:
            p_lo, p_hi = period_scalar_bounds(PeriodOffset(Fraction(0), total_quarters))
            phi_lo = Fraction.from_float(float(p_lo))
            phi_hi = Fraction.from_float(float(p_hi))
        # Use midpoint shift for clipping and track exact enclosure half-width.
        phi_mid = (phi_lo + phi_hi) / 2
        clipped = _clip_affine_1d(u1_lo_f, u1_hi_f, u2_lo_f, u2_hi_f, s_u, phi_mid)
        if clipped is None:
            continue
        cu1_lo, cu1_hi, cu2_lo, cu2_hi = clipped
        if not (cu1_lo < cu1_hi and cu2_lo < cu2_hi):
            continue
        cell_lowers.append(
            [
                max(b1_lo[0], fraction_down(cu1_lo)),
                max(b1_lo[1], fraction_down(v1_lo)),
                max(b2_lo[0], fraction_down(cu2_lo)),
                max(b2_lo[1], fraction_down(v2_lo)),
            ]
        )
        cell_uppers.append(
            [
                min(b1_hi[0], fraction_up(cu1_hi)),
                min(b1_hi[1], fraction_up(v1_hi)),
                min(b2_hi[0], fraction_up(cu2_hi)),
                min(b2_hi[1], fraction_up(v2_hi)),
            ]
        )
        if total_quarters != 0:
            phase_width = float(phi_hi - phi_lo)
            radius_f = float(cast(Fraction, a.radius_exact))
            err = float(np.nextafter(radius_f * phase_width * 2.0, np.inf))
            max_phase_err = max(max_phase_err, err)
    if not cell_lowers:
        return None, True
    return (
        CoincidentParameterRegion(
            cell_lower=np.asarray(cell_lowers, dtype=np.float64),
            cell_upper=np.asarray(cell_uppers, dtype=np.float64),
            partial=np.zeros((len(cell_lowers),), dtype=np.bool_),
            distance_bound=max_phase_err,
        ),
        False,
    )


def _exact_coincident_overlap(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
) -> tuple[CoincidentParameterRegion | None, bool]:
    """Certify exact clipped overlap for native-reported coincident surfaces."""
    if _coaxial_radial_separation(first.patch, second.patch):
        return None, True
    from ._boolean_coincidence import prove_surface_correspondence

    proof = prove_surface_correspondence(first.patch, second.patch)
    if proof is not None:
        m00, m01 = proof.matrix[0]
        m10, m11 = proof.matrix[1]
        t0, t1 = proof.offset
        if m01 == 0 and m10 == 0 and m00 != 0 and m11 != 0:
            b1_lo, b1_hi = first.lower, first.upper
            b2_lo, b2_hi = second.lower, second.upper
            u_clip = _clip_affine_1d(
                Fraction.from_float(b1_lo[0]),
                Fraction.from_float(b1_hi[0]),
                Fraction.from_float(b2_lo[0]),
                Fraction.from_float(b2_hi[0]),
                m00,
                t0,
            )
            v_clip = _clip_affine_1d(
                Fraction.from_float(b1_lo[1]),
                Fraction.from_float(b1_hi[1]),
                Fraction.from_float(b2_lo[1]),
                Fraction.from_float(b2_hi[1]),
                m11,
                t1,
            )
            if u_clip is None or v_clip is None:
                return None, True
            cu1_lo, cu1_hi, cu2_lo, cu2_hi = u_clip
            cv1_lo, cv1_hi, cv2_lo, cv2_hi = v_clip
            if not (
                cu1_lo < cu1_hi
                and cv1_lo < cv1_hi
                and cu2_lo < cu2_hi
                and cv2_lo < cv2_hi
            ):
                return None, False
            return (
                CoincidentParameterRegion(
                    cell_lower=np.asarray(
                        [
                            [
                                max(b1_lo[0], fraction_down(cu1_lo)),
                                max(b1_lo[1], fraction_down(cv1_lo)),
                                max(b2_lo[0], fraction_down(cu2_lo)),
                                max(b2_lo[1], fraction_down(cv2_lo)),
                            ]
                        ],
                        dtype=np.float64,
                    ),
                    cell_upper=np.asarray(
                        [
                            [
                                min(b1_hi[0], fraction_up(cu1_hi)),
                                min(b1_hi[1], fraction_up(cv1_hi)),
                                min(b2_hi[0], fraction_up(cu2_hi)),
                                min(b2_hi[1], fraction_up(cv2_hi)),
                            ]
                        ],
                        dtype=np.float64,
                    ),
                    partial=np.asarray([False], dtype=np.bool_),
                    distance_bound=0.0,
                ),
                False,
            )
    return _exact_coaxial_cylinder_overlap(first, second)


def _native_empty_is_refuted(
    first: SurfaceRegion,
    second: SurfaceRegion,
    native: NativeSsiResult,
    /,
) -> bool:
    """Return True when a native kEmpty status contradicts evidence or exact planes."""
    if (
        native.unresolved.shape[0] > 0
        or native.branches.shape[0] > 0
        or native.singularities.shape[0] > 0
        or native.overlap_coincident
    ):
        return True
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, PlanePatch):
        coincident = _coincident_planes(first, second)
        if coincident is not None and coincident is not False:
            return True
        if coincident is None:
            planar = _plane_plane_intersection(
                first, second, ParametricIntersectionPolicy()
            )
            if planar is not None and (
                planar.curves or planar.points or planar.coincident or planar.unresolved
            ):
                return True
    return False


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
        model, coeff_lo, coeff_hi = _lower_surfaces_with_bounds(first.patch, second.patch)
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
        coeff_lo=coeff_lo,
        coeff_hi=coeff_hi,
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
    full_lo = np.asarray([*b1_lo, *b2_lo], dtype=np.float64)
    full_hi = np.asarray([*b1_hi, *b2_hi], dtype=np.float64)
    if native.status == _STATUS_EMPTY:
        if _native_empty_is_refuted(first, second, native):
            return SurfaceIntersectionResult(
                unresolved=(UnresolvedParameterRegion(full_lo, full_hi, "continuation"),)
            )
        return SurfaceIntersectionResult()
    if native.status == _STATUS_COINCIDENT:
        coincident, disjoint = _exact_coincident_overlap(first, second)
        if coincident is not None:
            return SurfaceIntersectionResult(coincident=(coincident,))
        if disjoint:
            return SurfaceIntersectionResult()
        return SurfaceIntersectionResult(
            unresolved=(UnresolvedParameterRegion(full_lo, full_hi, "continuation"),)
        )
    periods = np.asarray(
        (*_surface_periods(first), *_surface_periods(second)),
        dtype=np.float64,
    )
    curves: list[IntersectionCurve] = []
    unresolved: list[UnresolvedParameterRegion] = []
    for index in range(native.branches.shape[0]):
        curve = _reconstruct_native_curve(
            first,
            second,
            native.branches[index],
            native.charts,
            native.singularities,
            periods,
        )
        if curve is None:
            reason = (
                "singular"
                if _branch_is_parabolic(native.branches[index], native.singularities)
                else "continuation"
            )
            unresolved.append(UnresolvedParameterRegion(full_lo, full_hi, reason))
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
        unresolved.append(UnresolvedParameterRegion(full_lo, full_hi, "continuation"))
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
    approximation_policy: FitPolicy | None = None,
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
    if approximation_policy is not None:
        _resolve_fit_tolerances(approximation_policy)
    native = _invoke_native_ssi(
        first,
        second,
        policy=selected,
        fit_splines=False,
        fit_position_tolerance=1.0e-6,
        fit_angular_tolerance=1.0e-4,
        step_size=step_size,
        max_steps=max_steps,
        max_depth=max_depth,
        max_boxes=max_boxes,
        parallelism=parallelism,
    )
    if native is None:
        return None
    return _native_result_to_surface_intersection(first, second, native)


def _build_fitted_branch(
    curve: IntersectionCurve,
    branch_row: np.void,
    native: NativeSsiResult,
    source_revisions: tuple[str, str],
    approximation_policy: FitPolicy,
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
    n_spans = max(0, np.unique(knots).size - 1)
    raw_pos = float(branch_row["certified_position_bound"])
    raw_ang = float(branch_row["certified_angular_bound"])
    reasons: list[str] = []
    if not bool(branch_row["fitted_certified"]):
        reasons.append("Native SSI spline fit was not certified.")
    if not math.isfinite(raw_pos) or raw_pos < 0.0:
        reasons.append("Native SSI spline position bound is non-finite or negative.")
        pos_bound = max(1.0, 2.0 * fit_pos_tol)
    else:
        pos_bound = raw_pos
        if pos_bound > fit_pos_tol:
            reasons.append(
                f"Position bound {pos_bound:g} exceeds policy tolerance {fit_pos_tol:g}."
            )
    if not math.isfinite(raw_ang) or raw_ang < 0.0:
        reasons.append("Native SSI spline angular bound is non-finite or negative.")
        ang_bound = math.pi
    else:
        ang_bound = raw_ang
    is_parabolic = _branch_is_parabolic(branch_row, native.singularities)
    jac_lower = (
        0.0
        if is_parabolic
        else _minimum_jacobian_lower_bound(
            np.asarray(curve.preconditioners, dtype=np.float64),
            np.asarray(curve.contractions, dtype=np.float64),
        )
    )
    regularity = bool(not is_parabolic and jac_lower > 0.0)
    non_self_intersection = False
    if isinstance(approximation_policy, CertifiedApproximationPolicy):
        if degree > approximation_policy.max_degree:
            reasons.append(
                f"Fitted spline degree {degree} exceeds max_degree {approximation_policy.max_degree}."
            )
        if n_spans > approximation_policy.max_spans:
            reasons.append(
                f"Fitted spline span count {n_spans} exceeds max_spans {approximation_policy.max_spans}."
            )
        if (
            approximation_policy.required_continuity in ("G1", "G2")
            and ang_bound > approximation_policy.angular_tolerance
        ):
            reasons.append(
                f"Angular bound {ang_bound:g} exceeds policy tolerance {approximation_policy.angular_tolerance:g}."
            )
        if (
            approximation_policy.required_continuity == "G2"
            or approximation_policy.curvature_tolerance is not None
        ):
            reasons.append(
                "Native SSI spline fitter does not certify G2 curvature bounds."
            )
        if approximation_policy.require_regularity_proof and not regularity:
            reasons.append(
                "Fitted branch lacks a positive Jacobian regularity lower bound."
            )
        if (
            approximation_policy.require_non_self_intersection_proof
            and not non_self_intersection
        ):
            reasons.append(
                "Native SSI spline fitter does not certify global non-self-intersection."
            )
    elif ang_bound > fit_ang_tol:
        reasons.append(
            f"Angular bound {ang_bound:g} exceeds policy tolerance {fit_ang_tol:g}."
        )
    fitted_ok = not reasons
    status: CertifiedApproximationStatus = "certified" if fitted_ok else "unresolved"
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
        regularity_certified=bool(fitted_ok and regularity),
        non_self_intersection_certified=non_self_intersection,
        differentiable_fixed_topology=bool(fitted_ok and not is_parabolic),
        reason="; ".join(reasons),
    )
    if (
        isinstance(approximation_policy, CertifiedApproximationPolicy)
        and evidence.status == "certified"
        and not evidence.within_policy(approximation_policy)
    ):
        evidence = CertifiedApproximationEvidence(
            status="unresolved",
            operation="native-ssi-spline-fit",
            source_revisions=source_revisions,
            target_revision=target_revision,
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            curvature_bound=None,
            minimum_jacobian_lower_bound=jac_lower,
            regularity_certified=False,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=False,
            reason="Native SSI spline fit did not satisfy CertifiedApproximationPolicy.",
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
    approximation_policy: FitPolicy,
    policy: ParametricIntersectionPolicy | None = None,
    step_size: float | None = None,
    max_steps: int = 4096,
    max_depth: int = 14,
    max_boxes: int = 4096,
    parallelism: int | None = None,
) -> tuple[FittedIntersectionBranch, ...]:
    """Compute certified bounded-approximation B-splines for every native SSI branch."""
    selected = ParametricIntersectionPolicy() if policy is None else policy
    fit_pos_tol, fit_ang_tol, policy_id = _resolve_fit_tolerances(approximation_policy)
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
    if native.status == _STATUS_EMPTY:
        if _native_empty_is_refuted(first, second, native):
            raise ValueError(
                "Native SSI returned an unverified empty status on intersecting surfaces."
            )
        return ()
    if native.status == _STATUS_COINCIDENT:
        raise ValueError(
            "Coincident surface regions have no 1D intersection curves to fit."
        )
    if native.status == _STATUS_UNRESOLVED and native.branches.shape[0] == 0:
        raise ValueError(
            "Native SSI was unresolved and produced no intersection branches to fit."
        )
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
            first, second, branch_row, native.charts, native.singularities, periods
        )
        if curve is None:
            raise ValueError(
                "Native SSI returned an uncertified or singular branch during spline fitting."
            )
        fitted_branches.append(
            _build_fitted_branch(
                curve,
                branch_row,
                native,
                source_revisions,
                approximation_policy,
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
