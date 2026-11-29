#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified single-rail, bi-rail, and piecewise-spine swept B-Rep constructors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import acos, atan2, cos, isfinite, pi, sin
from typing import assert_never, final

import equinox as eqx
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...typing import checked, parse
from .._bernstein_interval import siv_add, siv_mul
from .._rational import binary64_dot, binary64_norm, rational_cross
from ._bspline_embedding import (
    certify_bspline_patches_embedding,
    certify_surface_regularity,
)
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._constructors import BRepTessellationPolicy
from ._loft import (
    _assemble_brep_from_surfaces,
    _bspline_to_exact_curve,
    _coerce_profile_2d,
    _CollocationError,
    _ExactCurve,
    _ExactPlaneFrame,
    _ExactSurface,
    _finite_real_float,
    _float_to_fraction,
    _insert_knot,
    _knot_multiplicity,
    _lift_exact_2d_curve_to_plane,
    _ONE,
    _skin_exact_sections,
    _surface_v_continuity_ok,
    _TWO_PI,
    _validate_optional_direction,
    _validate_result_args,
    _ZERO,
    LoftSweepRefusalEvidenceStatus,
    LoftSweepStatus,
    SectionInput,
    SpineSegmentInput,
    SweepCornerMode,
    SweepFrameMode,
)
from ._model import BRepModel
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
)
from ._sweep_certify import (
    _certify_sweep_segment_bounds,
    _prepare_spine_enclosure,
    _rotate_vector_about_axis,
    _skin_3d_curve,
    _SpineSegment,
    _SweepCornerError,
    _SweepSegmentSpec,
    _SweepToleranceSpec,
)


_EXACT_SWEEP_POLICY_ID = canonical_fingerprint({"kind": "exact-native-sweep"})


@final
class BRepSweepSpec(StrictModule, NonTrainableState):
    """Specification for single-rail, bi-rail, and multi-segment profile sweep."""

    frame: SweepFrameMode = eqx.field(static=True)
    corner_mode: SweepCornerMode = eqx.field(static=True)
    fixed_direction: Array | None
    twist_radians: float = eqx.field(static=True)
    end_scale: float = eqx.field(static=True)
    capped: bool = eqx.field(static=True)
    approximation_policy: CertifiedApproximationPolicy | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        frame: SweepFrameMode = "rotation_minimizing",
        corner_mode: SweepCornerMode = "miter",
        fixed_direction: ArrayLike | None = None,
        twist_radians: float = 0.0,
        end_scale: float = 1.0,
        capped: bool = True,
        approximation_policy: CertifiedApproximationPolicy | None = None,
    ) -> None:
        parsed_frame = parse(frame, SweepFrameMode, "sweep.frame")
        parsed_corner = parse(corner_mode, SweepCornerMode, "sweep.corner_mode")
        direction = _validate_optional_direction(fixed_direction, "sweep.fixed_direction")
        if parsed_frame == "fixed_direction" and direction is None:
            raise ValueError(
                "sweep.fixed_direction is required when frame == 'fixed_direction'."
            )
        twist = _finite_real_float(twist_radians, "sweep.twist_radians")
        scale = positive_finite_float(end_scale, "sweep.end_scale")
        if not isinstance(capped, bool):
            raise TypeError("sweep.capped must be a boolean.")
        if approximation_policy is not None and not isinstance(
            approximation_policy, CertifiedApproximationPolicy
        ):
            raise TypeError(
                "sweep.approximation_policy must be a CertifiedApproximationPolicy or None."
            )
        self.frame = parsed_frame
        self.corner_mode = parsed_corner
        self.fixed_direction = direction
        self.twist_radians = twist
        self.end_scale = scale
        self.capped = capped
        self.approximation_policy = approximation_policy
        self.spec_id = canonical_fingerprint(
            {
                "kind": "brep-sweep-spec",
                "frame": parsed_frame,
                "corner_mode": parsed_corner,
                "fixed_direction": (
                    None if direction is None else array_tree_fingerprint(direction)
                ),
                "twist_radians": twist,
                "end_scale": scale,
                "capped": capped,
                "approximation_policy": (
                    None
                    if approximation_policy is None
                    else approximation_policy.policy_id
                ),
            }
        )


@final
class BRepSweepResult(StrictModule):
    """Result contract for single-rail, bi-rail, and multi-segment sweep."""

    status: LoftSweepStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    model: BRepModel | None
    surface_patches: tuple[BSplineSurfacePatch, ...]
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: LoftSweepStatus,
        reason: str = "",
        model: BRepModel | None = None,
        surface_patches: Sequence[BSplineSurfacePatch] = (),
        evidence: CertifiedApproximationEvidence | None = None,
        minimum_jacobian_lower_bound: float = 0.0,
    ) -> None:
        parsed_status, patches, jac_lower, result_id = _validate_result_args(
            kind="brep-sweep-result",
            status=status,
            reason=reason,
            model=model,
            surface_patches=tuple(surface_patches),
            evidence=evidence,
            minimum_jacobian_lower_bound=minimum_jacobian_lower_bound,
        )
        self.status = parsed_status
        self.reason = reason
        self.model = model
        self.surface_patches = patches
        self.evidence = evidence
        self.minimum_jacobian_lower_bound = jac_lower
        self.result_id = result_id

    @property
    def regularity_certified(self) -> bool:
        if self.evidence is not None:
            return self.evidence.regularity_certified
        return self.status == "certified" and self.minimum_jacobian_lower_bound > 0.0


def _trim_exact_curve_subrange(
    curve: _ExactCurve, u0: Fraction, u1: Fraction, /
) -> _ExactCurve:
    """Restrict a normalized _ExactCurve on [0, 1] to exact subrange [u0, u1]."""
    if u0 <= _ZERO and u1 >= _ONE:
        return curve
    p = curve.degree
    working = curve
    if u0 > _ZERO:
        mult0 = _knot_multiplicity(working.knots, u0)
        if mult0 < p:
            working = _insert_knot(working, u0, p - mult0)
    if u1 < _ONE:
        mult1 = _knot_multiplicity(working.knots, u1)
        if mult1 < p:
            working = _insert_knot(working, u1, p - mult1)
    first_u0 = working.knots.index(u0) if u0 > _ZERO else 0
    first_u1 = working.knots.index(u1) if u1 < _ONE else working.num_control_points
    ctrl_start = max(0, first_u0 - 1) if u0 > _ZERO else 0
    ctrl_end = first_u1 if u1 < _ONE else working.num_control_points
    sub_pts = working.hom_points[ctrl_start:ctrl_end]
    interior = tuple(k for k in working.knots if u0 < k < u1)
    span = u1 - u0
    sub_knots = (
        (_ZERO,) * (p + 1) + tuple((k - u0) / span for k in interior) + (_ONE,) * (p + 1)
    )
    return _ExactCurve(
        degree=p,
        knots=sub_knots,
        hom_points=sub_pts,
        dim=working.dim,
        conversion_error=working.conversion_error,
    )


def _is_straight_bspline(
    curve: _ExactCurve,
    /,
    *,
    u0: Fraction = _ZERO,
    u1: Fraction = _ONE,
    require_affine: bool = False,
) -> bool:
    """Certify exact rational collinearity and strict monotonicity over [u0, u1]."""
    if curve.conversion_error > 0.0:
        return False
    sub = _trim_exact_curve_subrange(curve, u0, u1)
    pts = sub.exact_control_points()
    if len(pts) < 2:
        return False
    p0 = pts[0]
    p_end = pts[-1]
    chord = (p_end[0] - p0[0], p_end[1] - p0[1], p_end[2] - p0[2])
    chord_sq = chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2]
    if chord_sq <= _ZERO:
        return False
    # Exact collinearity: every control point lies identically on the line p0 + t*chord.
    projs: list[Fraction] = []
    for pt in pts:
        rel = (pt[0] - p0[0], pt[1] - p0[1], pt[2] - p0[2])
        if rational_cross(rel, chord) != (_ZERO, _ZERO, _ZERO):
            return False
        projs.append(rel[0] * chord[0] + rel[1] * chord[1] + rel[2] * chord[2])
    # Exact strict monotonicity prevents reversals and vanishing interior tangents.
    if any(b <= a for a, b in zip(projs, projs[1:], strict=False)):
        return False
    if not require_affine:
        return True
    # Constant-speed affine parameterization requires equal weights and Greville abscissae.
    weights = sub.exact_weights()
    if any(w != weights[0] for w in weights[1:]):
        return False
    deg = sub.degree
    for idx, proj in enumerate(projs):
        grev = sum(sub.knots[idx + 1 : idx + deg + 1], _ZERO) / deg
        if proj != grev * chord_sq:
            return False
    return True


def _parse_spine_segment(item: SpineSegmentInput, /) -> _SpineSegment:
    if isinstance(item, tuple):
        if len(item) != 3 or not isinstance(item[0], AbstractCurve):
            raise TypeError(
                "A trimmed spine segment must be a (AbstractCurve, t0, t1) tuple."
            )
        curve = item[0]
        t0 = _finite_real_float(item[1], "spine.t0")
        t1 = _finite_real_float(item[2], "spine.t1")
        if t1 <= t0:
            raise ValueError("Spine segment parameter interval must be increasing.")
    elif isinstance(item, AbstractCurve):
        curve = item
        domain = curve.parameter_domain
        if domain is not None:
            t0, t1 = float(domain[0]), float(domain[1])
        elif isinstance(curve, LineCurve):
            t0, t1 = 0.0, 1.0
        elif isinstance(curve, (CircleCurve, EllipseCurve)):
            t0, t1 = 0.0, _TWO_PI
        else:
            t0, t1 = 0.0, 1.0
    else:
        raise TypeError(
            "spine must be an AbstractCurve or sequence of AbstractCurve segments."
        )
    if curve.ambient_dimension != 3:
        raise ValueError("Sweep spine curves must be three-dimensional.")
    exact_bs = _bspline_to_exact_curve(curve) if isinstance(curve, BSplineCurve) else None
    is_straight = isinstance(curve, (LineCurve, ExactLineCurve))
    if exact_bs is not None:
        dom = curve.parameter_domain
        if dom is not None and dom[1] > dom[0]:
            u0 = (_float_to_fraction(t0) - _float_to_fraction(dom[0])) / (
                _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
            )
            u1 = (_float_to_fraction(t1) - _float_to_fraction(dom[0])) / (
                _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
            )
            u0 = max(_ZERO, min(_ONE, u0))
            u1 = max(_ZERO, min(_ONE, u1))
        else:
            u0, u1 = _ZERO, _ONE
        is_straight = u1 > u0 and _is_straight_bspline(exact_bs, u0=u0, u1=u1)
    return _SpineSegment(
        curve=curve, t0=t0, t1=t1, exact_bspline=exact_bs, is_straight=is_straight
    )


def _segment_is_exact_affine_straight(segment: _SpineSegment, /) -> bool:
    if isinstance(segment.curve, (LineCurve, ExactLineCurve)):
        return True
    if segment.exact_bspline is None or not segment.is_straight:
        return False
    dom = segment.curve.parameter_domain
    if dom is not None and dom[1] > dom[0]:
        u0 = (_float_to_fraction(segment.t0) - _float_to_fraction(dom[0])) / (
            _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
        )
        u1 = (_float_to_fraction(segment.t1) - _float_to_fraction(dom[0])) / (
            _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
        )
    else:
        u0, u1 = _ZERO, _ONE
    return _is_straight_bspline(segment.exact_bspline, u0=u0, u1=u1, require_affine=True)


def _normalize_spine_segments(
    spine: SpineSegmentInput | Sequence[SpineSegmentInput], /
) -> tuple[_SpineSegment, ...]:
    if isinstance(spine, AbstractCurve):
        return (_parse_spine_segment(spine),)
    if (
        isinstance(spine, tuple)
        and len(spine) == 3
        and isinstance(spine[0], AbstractCurve)
        and isinstance(spine[1], (int, float))
        and not isinstance(spine[1], bool)
        and isinstance(spine[2], (int, float))
        and not isinstance(spine[2], bool)
    ):
        trimmed: SpineSegmentInput = (spine[0], float(spine[1]), float(spine[2]))
        return (_parse_spine_segment(trimmed),)
    items: list[_SpineSegment] = []
    for raw_seg in spine:
        if isinstance(raw_seg, AbstractCurve):
            items.append(_parse_spine_segment(raw_seg))
        elif (
            isinstance(raw_seg, tuple)
            and len(raw_seg) == 3
            and isinstance(raw_seg[0], AbstractCurve)
            and isinstance(raw_seg[1], (int, float))
            and not isinstance(raw_seg[1], bool)
            and isinstance(raw_seg[2], (int, float))
            and not isinstance(raw_seg[2], bool)
        ):
            items.append(
                _parse_spine_segment((raw_seg[0], float(raw_seg[1]), float(raw_seg[2])))
            )
        else:
            raise TypeError(
                "spine sequence entries must be AbstractCurve or (AbstractCurve, t0, t1)."
            )
    segments = tuple(items)
    if not segments:
        raise ValueError("Sweep spine requires at least one curve segment.")
    for idx in range(len(segments) - 1):
        p_end, _, _ = segments[idx].evaluate_jet(1.0)
        p_next, _, _ = segments[idx + 1].evaluate_jet(0.0)
        scale = max(1.0, float(binary64_norm(p_end)), float(binary64_norm(p_next)))
        if float(binary64_norm(p_end - p_next)) > 1.0e-7 * scale:
            raise ValueError(
                f"Piecewise spine segments {idx} and {idx + 1} are not G0 connected."
            )
    return segments


def _initial_rmf_normal(
    tangent: np.ndarray, fixed_hint: np.ndarray | None, /
) -> np.ndarray:
    if fixed_hint is not None:
        h = fixed_hint / float(binary64_norm(fixed_hint))
        proj = h - float(binary64_dot(h, tangent)) * tangent
        nrm = float(binary64_norm(proj))
        if nrm > 1.0e-6:
            return proj / nrm
    ref = (
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        if abs(float(tangent[2])) < 0.9
        else np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    )
    proj = ref - float(binary64_dot(ref, tangent)) * tangent
    return proj / float(binary64_norm(proj))


def _transport_frame_across_corner(
    e1_in: np.ndarray, t_in: np.ndarray, t_out: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate incoming frame minimally around t_in x t_out to align with t_out."""
    dot_t = float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0))
    axis = np.cross(t_in, t_out)
    axis_nrm = float(binary64_norm(axis))
    if dot_t < 0.0 and axis_nrm <= 1.0e-12:
        raise _SweepCornerError(
            "Spine tangent reverses 180 degrees at corner; minimal frame transport is undefined."
        )
    if dot_t >= 0.0 and axis_nrm <= 1.0e-12:
        e1 = e1_in - float(binary64_dot(e1_in, t_out)) * t_out
        e1_nrm = float(binary64_norm(e1))
        if e1_nrm <= 1.0e-12:
            raise _SweepCornerError("Incoming sweep frame is degenerate at corner.")
        e1 = e1 / e1_nrm
        return e1, np.cross(t_out, e1)
    angle = atan2(axis_nrm, dot_t)
    axis = axis / axis_nrm
    e1_rot = _rotate_vector_about_axis(e1_in, axis, angle)
    e1 = e1_rot - float(binary64_dot(e1_rot, t_out)) * t_out
    e1_nrm = float(binary64_norm(e1))
    if e1_nrm <= 1.0e-12:
        raise _SweepCornerError("Transported sweep frame collapsed at corner.")
    e1 = e1 / e1_nrm
    return e1, np.cross(t_out, e1)


@dataclass(frozen=True, slots=True)
class _SampledFrames:
    s_local: np.ndarray
    positions: np.ndarray
    tangents: np.ndarray
    e1: np.ndarray
    e2: np.ndarray


def _frames_frenet(
    s_values: np.ndarray,
    tangents: np.ndarray,
    d1_arr: np.ndarray,
    d2_arr: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    for idx in range(count):
        speed_sq = float(binary64_dot(d1_arr[idx], d1_arr[idx]))
        b_raw = np.cross(d1_arr[idx], d2_arr[idx])
        b_nrm = float(binary64_norm(b_raw))
        if not isfinite(b_nrm) or b_nrm <= 1.0e-10 * speed_sq:
            return (
                e1,
                e2,
                (
                    f"Frenet frame is undefined at zero-curvature inflection point (s={float(s_values[idx]):.4f})."
                ),
            )
        b_vec = b_raw / b_nrm
        if idx > 0 and float(binary64_dot(e2[idx - 1], b_vec)) < 0.0:
            return (
                e1,
                e2,
                (
                    f"Frenet binormal flips sign across an inflection between "
                    f"s={float(s_values[idx - 1]):.4f} and s={float(s_values[idx]):.4f}."
                ),
            )
        n_vec = np.cross(b_vec, tangents[idx])
        e1[idx] = n_vec / float(binary64_norm(n_vec))
        e2[idx] = b_vec
    return e1, e2, ""


def _frames_rmf(
    positions: np.ndarray,
    tangents: np.ndarray,
    fixed_direction: np.ndarray | None,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = positions.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if carry_e1 is not None and carry_tangent is not None:
        e1[0], e2[0] = _transport_frame_across_corner(
            carry_e1, carry_tangent, tangents[0]
        )
    else:
        e1[0] = _initial_rmf_normal(tangents[0], fixed_direction)
        e2[0] = np.cross(tangents[0], e1[0])
    # Exact double-reflection Bishop RMF (Wang, Juttler, Zheng & Liu 2008).
    for idx in range(count - 1):
        v1 = positions[idx + 1] - positions[idx]
        c1 = float(binary64_dot(v1, v1))
        if c1 > 1.0e-24:
            r_l = e1[idx] - (2.0 / c1) * float(binary64_dot(v1, e1[idx])) * v1
            t_l = tangents[idx] - (2.0 / c1) * float(binary64_dot(v1, tangents[idx])) * v1
        else:
            r_l, t_l = e1[idx], tangents[idx]
        v2 = tangents[idx + 1] - t_l
        c2 = float(binary64_dot(v2, v2))
        r_next = (
            r_l - (2.0 / c2) * float(binary64_dot(v2, r_l)) * v2 if c2 > 1.0e-24 else r_l
        )
        r_next = (
            r_next - float(binary64_dot(r_next, tangents[idx + 1])) * tangents[idx + 1]
        )
        r_next = r_next / float(binary64_norm(r_next))
        e1[idx + 1] = r_next
        e2[idx + 1] = np.cross(tangents[idx + 1], r_next)
    return e1, e2, ""


def _frames_fixed_direction(
    s_values: np.ndarray, tangents: np.ndarray, fixed_direction: np.ndarray | None, /
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if fixed_direction is None:
        return e1, e2, "fixed_direction is required for fixed_direction frame."
    up_hat = fixed_direction / float(binary64_norm(fixed_direction))
    for idx in range(count):
        proj = up_hat - float(binary64_dot(up_hat, tangents[idx])) * tangents[idx]
        nrm = float(binary64_norm(proj))
        if nrm <= 1.0e-8:
            return (
                e1,
                e2,
                (
                    f"Spine tangent becomes parallel to fixed_direction at s={float(s_values[idx]):.4f}."
                ),
            )
        e2_vec = proj / nrm
        e1_vec = np.cross(e2_vec, tangents[idx])
        e1[idx] = e1_vec / float(binary64_norm(e1_vec))
        e2[idx] = e2_vec
    return e1, e2, ""


def _frames_guide_normal(
    s_values: np.ndarray,
    positions: np.ndarray,
    tangents: np.ndarray,
    guide_segment: _SpineSegment | None,
    guide_s0: float,
    guide_s1: float,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if guide_segment is None:
        return e1, e2, "SweepFrameMode 'guide_normal' requires a guide_rail curve."
    for idx, s in enumerate(s_values.tolist()):
        g_pt, _, _ = guide_segment.evaluate_jet(
            guide_s0 + float(s) * (guide_s1 - guide_s0)
        )
        delta = g_pt - positions[idx]
        perp = delta - float(binary64_dot(delta, tangents[idx])) * tangents[idx]
        nrm = float(binary64_norm(perp))
        if nrm <= 1.0e-10:
            return e1, e2, f"Guide rail is collinear with spine tangent at s={s:.4f}."
        e1_vec = perp / nrm
        e1[idx] = e1_vec
        e2[idx] = np.cross(tangents[idx], e1_vec)
    return e1, e2, ""


def _compute_segment_frames(
    segment: _SpineSegment,
    s_values: np.ndarray,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_segment: _SpineSegment | None,
    guide_s0: float,
    guide_s1: float,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
) -> tuple[_SampledFrames | None, str]:
    """Compute right-handed orthonormal frames (E1, E2, T) along one spine segment."""
    count = s_values.shape[0]
    positions = np.empty((count, 3), dtype=np.float64)
    d1_arr = np.empty((count, 3), dtype=np.float64)
    d2_arr = np.empty((count, 3), dtype=np.float64)
    tangents = np.empty((count, 3), dtype=np.float64)
    for idx, s in enumerate(s_values.tolist()):
        p, d1, d2 = segment.evaluate_jet(float(s))
        speed = float(binary64_norm(d1))
        if not isfinite(speed) or speed <= 1.0e-12:
            return None, f"Spine tangent vanishes at local parameter s={s:.4f}."
        positions[idx], d1_arr[idx], d2_arr[idx] = p, d1, d2
        tangents[idx] = d1 / speed

    match frame_mode:
        case "frenet":
            e1, e2, err = _frames_frenet(s_values, tangents, d1_arr, d2_arr)
        case "rotation_minimizing":
            e1, e2, err = _frames_rmf(
                positions, tangents, fixed_direction, carry_e1, carry_tangent
            )
        case "fixed_direction":
            e1, e2, err = _frames_fixed_direction(s_values, tangents, fixed_direction)
        case "guide_normal":
            e1, e2, err = _frames_guide_normal(
                s_values, positions, tangents, guide_segment, guide_s0, guide_s1
            )
        case _ as unreachable:
            assert_never(unreachable)
    if err:
        return None, err
    return (
        _SampledFrames(
            s_local=s_values, positions=positions, tangents=tangents, e1=e1, e2=e2
        ),
        "",
    )


def _apply_twist_and_scale(
    frames: _SampledFrames,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scaled & twisted (E1, E2) basis arrays and scalar scale array."""
    count = frames.s_local.shape[0]
    e1_out = np.empty((count, 3), dtype=np.float64)
    e2_out = np.empty((count, 3), dtype=np.float64)
    scales = np.empty((count,), dtype=np.float64)
    for idx, s_loc in enumerate(frames.s_local.tolist()):
        s_glob = s_global_start + float(s_loc) * (s_global_end - s_global_start)
        phi = s_glob * twist_radians
        scale = 1.0 + s_glob * (end_scale - 1.0)
        cp, sp = cos(phi), sin(phi)
        e1_rot = cp * frames.e1[idx] + sp * frames.e2[idx]
        e2_rot = -sp * frames.e1[idx] + cp * frames.e2[idx]
        e1_out[idx] = scale * e1_rot
        e2_out[idx] = scale * e2_rot
        scales[idx] = scale
    return e1_out, e2_out, scales


def _exact_frame_from_vectors(
    origin: np.ndarray, e1: np.ndarray, e2: np.ndarray, /
) -> _ExactPlaneFrame:
    return _ExactPlaneFrame(
        origin=(
            _float_to_fraction(float(origin[0])),
            _float_to_fraction(float(origin[1])),
            _float_to_fraction(float(origin[2])),
        ),
        first_axis=(
            _float_to_fraction(float(e1[0])),
            _float_to_fraction(float(e1[1])),
            _float_to_fraction(float(e1[2])),
        ),
        second_axis=(
            _float_to_fraction(float(e2[0])),
            _float_to_fraction(float(e2[1])),
            _float_to_fraction(float(e2[2])),
        ),
    )


def _placed_section_exact(
    profile_2d: _ExactCurve,
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    /,
) -> tuple[_ExactCurve, _ExactPlaneFrame]:
    frame = _exact_frame_from_vectors(origin, e1, e2)
    return _lift_exact_2d_curve_to_plane(profile_2d, frame), frame


def _miter_projected_section(
    profile_2d: _ExactCurve,
    corner: np.ndarray,
    e1_in: np.ndarray,
    e2_in: np.ndarray,
    t_in: np.ndarray,
    t_out: np.ndarray,
    /,
) -> _ExactCurve:
    """Project profile along t_in onto the exact corner bisector plane."""
    t_bis = t_in + t_out
    t_bis = t_bis / float(binary64_norm(t_bis))
    denom = float(binary64_dot(t_in, t_bis))
    # Linear map in (x, y): corner + x * (e1_in - (e1_in.t_bis/denom) t_in) + y * (...)
    e1_m = e1_in - (float(binary64_dot(e1_in, t_bis)) / denom) * t_in
    e2_m = e2_in - (float(binary64_dot(e2_in, t_bis)) / denom) * t_in
    frame = _exact_frame_from_vectors(corner, e1_m, e2_m)
    return _lift_exact_2d_curve_to_plane(profile_2d, frame)


def _sweep_linear_segment(
    seg_spec: _SweepSegmentSpec,
    *,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    pinned_start: _ExactCurve | None,
    pinned_end: _ExactCurve | None,
) -> tuple[
    _ExactSurface | None,
    _ExactPlaneFrame | None,
    _ExactPlaneFrame | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    str,
]:
    frames, err = _compute_segment_frames(
        seg_spec.segment,
        np.asarray((0.0, 1.0), dtype=np.float64),
        frame_mode=seg_spec.frame_mode,
        fixed_direction=seg_spec.fixed_direction,
        guide_segment=None,
        guide_s0=seg_spec.guide_s0,
        guide_s1=seg_spec.guide_s1,
        carry_e1=carry_e1,
        carry_tangent=carry_tangent,
    )
    if frames is None:
        return None, None, None, None, None, 0.0, 0.0, err
    e1_ts, e2_ts, _ = _apply_twist_and_scale(
        frames,
        seg_spec.s_global_start,
        seg_spec.s_global_end,
        seg_spec.twist_radians,
        seg_spec.end_scale,
    )
    sec0, frame0 = _placed_section_exact(
        seg_spec.profile_2d, frames.positions[0], e1_ts[0], e2_ts[0]
    )
    sec1, frame1 = _placed_section_exact(
        seg_spec.profile_2d, frames.positions[1], e1_ts[1], e2_ts[1]
    )
    s0 = sec0 if pinned_start is None else pinned_start
    s1 = sec1 if pinned_end is None else pinned_end
    if pinned_start is not None or pinned_end is not None:
        p0_arr = s0.control_points_float()
        p1_arr = s1.control_points_float()
        t_seg = frames.tangents[0]
        for idx in range(p0_arr.shape[0]):
            if float(binary64_dot(p1_arr[idx] - p0_arr[idx], t_seg)) <= 1.0e-12:
                return (
                    None,
                    None,
                    None,
                    None,
                    None,
                    0.0,
                    0.0,
                    "Mitered corner inverts sweep segment along spine tangent (cusp/self-intersection).",
                )
    surf = _skin_exact_sections(
        (s0, s1),
        (_ZERO, _ONE),
        ruled=True,
        start_continuity="C0",
        end_continuity="C0",
        start_tangent=None,
        end_tangent=None,
        max_degree=1,
    )
    return surf, frame0, frame1, frames.e1[-1], frames.tangents[-1], 0.0, 0.0, ""


def _sweep_single_segment_surface(
    seg_spec: _SweepSegmentSpec,
    *,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    pinned_start: _ExactCurve | None,
    pinned_end: _ExactCurve | None,
    close_seam: bool = False,
    policy: CertifiedApproximationPolicy | None,
) -> tuple[
    _ExactSurface | None,
    _ExactPlaneFrame | None,
    _ExactPlaneFrame | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    str,
]:
    """Build one certified BSplineSurfacePatch along a smooth spine segment."""
    exact_straight_ok = seg_spec.segment.is_straight and (
        seg_spec.end_scale == 1.0 or _segment_is_exact_affine_straight(seg_spec.segment)
    )
    if (
        exact_straight_ok
        and abs(seg_spec.twist_radians) == 0.0
        and seg_spec.guide_segment is None
        and seg_spec.frame_mode != "frenet"
        and not close_seam
    ):
        return _sweep_linear_segment(
            seg_spec,
            carry_e1=carry_e1,
            carry_tangent=carry_tangent,
            pinned_start=pinned_start,
            pinned_end=pinned_end,
        )

    pos_tol = 1.0e-6 if policy is None else policy.position_tolerance
    ang_tol = 1.0e-4 if policy is None else policy.angular_tolerance
    max_spans = 64 if policy is None else policy.max_spans
    max_degree = 5 if policy is None else min(3, policy.max_degree)
    need_angular = policy is not None and policy.required_continuity != "G0"
    tol_spec = _SweepToleranceSpec(
        pos_tol=pos_tol, ang_tol=ang_tol, need_angular=need_angular
    )

    prep = _prepare_spine_enclosure(seg_spec.segment)
    guide_prep = (
        None
        if seg_spec.guide_segment is None
        else _prepare_spine_enclosure(seg_spec.guide_segment)
    )

    # Probe curve turning to choose sensible initial span density.
    probe_s = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    probe_frames, err = _compute_segment_frames(
        seg_spec.segment,
        probe_s,
        frame_mode=seg_spec.frame_mode,
        fixed_direction=seg_spec.fixed_direction,
        guide_segment=seg_spec.guide_segment,
        guide_s0=seg_spec.guide_s0,
        guide_s1=seg_spec.guide_s1,
        carry_e1=carry_e1,
        carry_tangent=carry_tangent,
    )
    if probe_frames is None:
        return None, None, None, None, None, 0.0, 0.0, err
    turn = sum(
        acos(
            float(
                np.clip(
                    binary64_dot(probe_frames.tangents[i], probe_frames.tangents[i + 1]),
                    -1.0,
                    1.0,
                )
            )
        )
        for i in range(probe_s.shape[0] - 1)
    )
    n_spans = max(4, min(max_spans, int(4.0 * (turn + seg_spec.twist_turn)) + 4))

    last_pos_err = float("inf")
    last_ang_err = float("inf")
    while True:
        s_vals = np.linspace(0.0, 1.0, n_spans + 1, dtype=np.float64)
        frames, err = _compute_segment_frames(
            seg_spec.segment,
            s_vals,
            frame_mode=seg_spec.frame_mode,
            fixed_direction=seg_spec.fixed_direction,
            guide_segment=seg_spec.guide_segment,
            guide_s0=seg_spec.guide_s0,
            guide_s1=seg_spec.guide_s1,
            carry_e1=carry_e1,
            carry_tangent=carry_tangent,
        )
        if frames is None:
            return None, None, None, None, None, 0.0, 0.0, err
        e1_ts, e2_ts, _ = _apply_twist_and_scale(
            frames,
            seg_spec.s_global_start,
            seg_spec.s_global_end,
            seg_spec.twist_radians,
            seg_spec.end_scale,
        )
        sections: list[_ExactCurve] = []
        frame0: _ExactPlaneFrame | None = None
        frame1: _ExactPlaneFrame | None = None
        for idx in range(s_vals.shape[0]):
            sec_i, fr_i = _placed_section_exact(
                seg_spec.profile_2d, frames.positions[idx], e1_ts[idx], e2_ts[idx]
            )
            if idx == 0:
                frame0 = fr_i
                if pinned_start is not None:
                    sec_i = pinned_start
            elif idx == s_vals.shape[0] - 1:
                frame1 = fr_i
                if close_seam:
                    sec_i = sections[0]
                elif pinned_end is not None:
                    sec_i = pinned_end
            sections.append(sec_i)
        v_params = tuple(Fraction(k, n_spans) for k in range(n_spans + 1))
        surf = _skin_exact_sections(
            sections,
            v_params,
            ruled=False,
            start_continuity="C0",
            end_continuity="C0",
            start_tangent=None,
            end_tangent=None,
            max_degree=max_degree,
        )
        cont_ok, cont_err = _surface_v_continuity_ok(surf, policy)
        if not cont_ok:
            return None, None, None, None, None, 0.0, 0.0, cont_err

        c_tilde = _skin_3d_curve(frames.positions, v_params, max_degree)
        e1_tilde = _skin_3d_curve(e1_ts, v_params, max_degree)
        e2_tilde = _skin_3d_curve(e2_ts, v_params, max_degree)
        cert_ok, last_pos_err, last_ang_err, cert_err = _certify_sweep_segment_bounds(
            seg_spec,
            prep,
            guide_prep,
            surf,
            (c_tilde, e1_tilde, e2_tilde),
            tol_spec,
            e1_start=frames.e1[0],
            e2_start=frames.e2[0],
        )
        if cert_err:
            return None, None, None, None, None, last_pos_err, last_ang_err, cert_err
        if cert_ok:
            return (
                surf,
                frame0,
                frame1,
                frames.e1[-1],
                frames.tangents[-1],
                last_pos_err,
                last_ang_err,
                "",
            )
        if n_spans >= max_spans:
            return (
                None,
                None,
                None,
                None,
                None,
                last_pos_err,
                last_ang_err,
                (
                    f"Sweep approximation reached max_spans={max_spans} with "
                    f"position_bound={last_pos_err:.3e} (tol {pos_tol:.3e}), "
                    f"angular_bound={last_ang_err:.3e} (tol {ang_tol:.3e})."
                ),
            )
        n_spans = min(max_spans, 2 * n_spans)


def _expand_round_corners(
    segments: Sequence[_SpineSegment],
    profile_radius: float,
    /,
    *,
    closed_spine: bool = False,
) -> tuple[tuple[_SpineSegment, ...], str]:
    """Replace G0 corners with trimmed legs + exact circular-arc fillet segments."""
    num_seg = len(segments)
    if num_seg <= 1:
        return tuple(segments), ""
    num_corners = num_seg if closed_spine else num_seg - 1
    lengths = [seg.arc_length() for seg in segments]
    setbacks = [0.0] * num_corners
    arc_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None] = [
        None
    ] * num_corners
    for k in range(num_corners):
        nxt = (k + 1) % num_seg
        if not (segments[k].is_straight and segments[nxt].is_straight):
            return (
                (),
                "Round corner transitions currently require straight segments adjacent to G0 corners.",
            )
        c_pt, d_in, _ = segments[k].evaluate_jet(1.0)
        _, d_out, _ = segments[nxt].evaluate_jet(0.0)
        t_in = d_in / float(binary64_norm(d_in))
        t_out = d_out / float(binary64_norm(d_out))
        dot_t = float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0))
        theta = acos(dot_t)
        if theta <= 1.0e-8:
            continue
        if theta >= pi - 1.0e-6:
            return (), f"Spine reverses 180 degrees at corner {k}."
        half_tan = sin(0.5 * theta) / cos(0.5 * theta)
        d_avail = 0.4 * min(lengths[k], lengths[nxt])
        r_max = d_avail / half_tan
        r_pref = max(1.5 * profile_radius, 0.25 * min(lengths[k], lengths[nxt]))
        r_corner = min(r_pref, r_max)
        setback = r_corner * half_tan
        if setback <= 1.0e-12:
            return (), f"Insufficient segment length for round transition at corner {k}."
        setbacks[k] = setback
        b_axis = np.cross(t_in, t_out)
        b_axis = b_axis / float(binary64_norm(b_axis))
        n_in = np.cross(b_axis, t_in)
        c_in = c_pt - setback * t_in
        center = c_in + r_corner * n_in
        first_axis = -n_in
        second_axis = t_in
        arc_specs[k] = (center, first_axis, second_axis, r_corner, theta)

    expanded: list[_SpineSegment] = []
    for k, seg in enumerate(segments):
        p0, _, _ = seg.evaluate_jet(0.0)
        p1, _, _ = seg.evaluate_jet(1.0)
        length = lengths[k]
        trim_start = setbacks[(k - 1) % num_seg] if (closed_spine or k > 0) else 0.0
        trim_end = setbacks[k] if (closed_spine or k < num_seg - 1) else 0.0
        if trim_start + trim_end >= length - 1.0e-9:
            return (), f"Round corner setbacks exceed length of spine segment {k}."
        direction = (p1 - p0) / length
        new_p0 = p0 + trim_start * direction
        new_p1 = p1 - trim_end * direction
        expanded.append(
            _SpineSegment(
                curve=ExactLineCurve(new_p0, new_p1),
                t0=0.0,
                t1=1.0,
                exact_bspline=None,
                is_straight=True,
            )
        )
        if k < num_corners:
            arc_spec = arc_specs[k]
            if arc_spec is not None:
                center, ax1, ax2, radius, theta = arc_spec
                arc_curve = CircleCurve(center, ax1, ax2, radius)
                expanded.append(
                    _SpineSegment(
                        curve=arc_curve,
                        t0=0.0,
                        t1=theta,
                        exact_bspline=None,
                        is_straight=False,
                    )
                )
    return tuple(expanded), ""


def _check_sweep_policy(
    spec: BRepSweepSpec, is_exact_linear: bool, /
) -> BRepSweepResult | None:
    if is_exact_linear:
        return None
    policy = spec.approximation_policy
    if policy is None:
        return BRepSweepResult(
            status="unsupported",
            reason=(
                "Curved, twisted, bi-rail, rounded-conic, or round-corner sweep requires an explicit "
                "CertifiedApproximationPolicy."
            ),
        )
    if policy.mode == "exact_only":
        refusal = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_sweep",
            source_revisions=(spec.spec_id,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses non-exact sweep approximation.",
        )
        return BRepSweepResult(
            status="unsupported", reason=refusal.reason, evidence=refusal
        )
    return None


def _compute_closed_spine_holonomy(
    segments: Sequence[_SpineSegment],
    cum_s: Sequence[float],
    spec: BRepSweepSpec,
    fixed_dir_np: np.ndarray | None,
    guide_seg: _SpineSegment | None,
    /,
) -> tuple[float, str]:
    """Compute signed holonomy angle (radians) of moving frame around a closed spine."""
    carry_e1: np.ndarray | None = None
    carry_tan: np.ndarray | None = None
    first_e1: np.ndarray | None = None
    first_e2: np.ndarray | None = None
    first_tan: np.ndarray | None = None
    for k, seg in enumerate(segments):
        s_probe = (
            np.asarray((0.0, 1.0), dtype=np.float64)
            if seg.is_straight
            else np.linspace(0.0, 1.0, 65, dtype=np.float64)
        )
        fr_k, err = _compute_segment_frames(
            seg,
            s_probe,
            frame_mode=spec.frame,
            fixed_direction=fixed_dir_np,
            guide_segment=guide_seg,
            guide_s0=cum_s[k],
            guide_s1=cum_s[k + 1],
            carry_e1=carry_e1 if spec.frame == "rotation_minimizing" else None,
            carry_tangent=carry_tan if spec.frame == "rotation_minimizing" else None,
        )
        if fr_k is None:
            return 0.0, err
        if k == 0:
            first_e1, first_e2, first_tan = fr_k.e1[0], fr_k.e2[0], fr_k.tangents[0]
        carry_e1, carry_tan = fr_k.e1[-1], fr_k.tangents[-1]
    if (
        first_e1 is None
        or first_e2 is None
        or first_tan is None
        or carry_e1 is None
        or carry_tan is None
    ):
        return 0.0, "Closed spine has no segments."
    e1_closed, _ = _transport_frame_across_corner(carry_e1, carry_tan, first_tan)
    holonomy = atan2(
        float(binary64_dot(e1_closed, first_e2)),
        float(binary64_dot(e1_closed, first_e1)),
    )
    return holonomy, ""


def _precompute_miter_interfaces(
    profile_2d: _ExactCurve,
    active_segments: Sequence[_SpineSegment],
    cum_s: Sequence[float],
    spec: BRepSweepSpec,
    fixed_dir_np: np.ndarray | None,
    guide_seg: _SpineSegment | None,
    /,
    *,
    closed_spine: bool = False,
    effective_twist: float = 0.0,
) -> tuple[dict[int, _ExactCurve], str]:
    interfaces: dict[int, _ExactCurve] = {}
    probe_e1: np.ndarray | None = None
    probe_tan: np.ndarray | None = None
    num_seg = len(active_segments)
    for k, seg in enumerate(active_segments):
        s_probe = (
            np.asarray((0.0, 1.0), dtype=np.float64)
            if seg.is_straight
            else np.linspace(0.0, 1.0, 65, dtype=np.float64)
        )
        fr_k, fr_err = _compute_segment_frames(
            seg,
            s_probe,
            frame_mode=spec.frame,
            fixed_direction=fixed_dir_np,
            guide_segment=guide_seg,
            guide_s0=cum_s[k],
            guide_s1=cum_s[k + 1],
            carry_e1=probe_e1 if spec.frame == "rotation_minimizing" else None,
            carry_tangent=probe_tan if spec.frame == "rotation_minimizing" else None,
        )
        if fr_k is None:
            return {}, fr_err
        e1_ts, e2_ts, _ = _apply_twist_and_scale(
            fr_k, cum_s[k], cum_s[k + 1], effective_twist, spec.end_scale
        )
        has_corner_k = k < num_seg - 1 or closed_spine
        if has_corner_k:
            nxt = (k + 1) % num_seg
            _, d_out, _ = active_segments[nxt].evaluate_jet(0.0)
            out_nrm = float(binary64_norm(d_out))
            if out_nrm <= 1.0e-12:
                return {}, f"Spine tangent vanishes after miter corner {k}."
            t_out = d_out / out_nrm
            t_in = fr_k.tangents[-1]
            theta = acos(float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0)))
            if theta >= pi - 1.0e-6:
                return {}, f"Spine reverses 180 degrees at miter corner {k}."
            if theta > 1.0e-8:
                interfaces[k] = _miter_projected_section(
                    profile_2d, fr_k.positions[-1], e1_ts[-1], e2_ts[-1], t_in, t_out
                )
        probe_e1, probe_tan = fr_k.e1[-1], fr_k.tangents[-1]
    return interfaces, ""


def _certify_patch_sequence_regularity(
    patches: Sequence[BSplineSurfacePatch], /
) -> tuple[bool, float, str]:
    min_jac_lo = float("inf")
    for seg_idx, patch in enumerate(patches):
        ok_k, jac_k, reason_k = certify_surface_regularity(patch)
        if not ok_k:
            return False, 0.0, f"Segment {seg_idx}: {reason_k}"
        min_jac_lo = min(min_jac_lo, jac_k)
    return True, min_jac_lo, ""


def _sweep_refusal_result(
    spec_id: str,
    policy_id: str,
    reason: str,
    *,
    result_status: LoftSweepStatus = "unresolved",
    evidence_status: LoftSweepRefusalEvidenceStatus = "refused",
    patches: tuple[BSplineSurfacePatch, ...] = (),
    pos_bound: float = 0.0,
    ang_bound: float = 0.0,
    min_jac_lo: float = 0.0,
    reg_ok: bool = False,
) -> BRepSweepResult:
    safe_pos = pos_bound if isfinite(pos_bound) and pos_bound >= 0.0 else 0.0
    safe_ang = ang_bound if isfinite(ang_bound) and ang_bound >= 0.0 else 0.0
    ev = CertifiedApproximationEvidence(
        status=evidence_status,
        operation="brep_sweep",
        source_revisions=(spec_id,),
        target_revision="",
        policy_id=policy_id,
        position_bound=safe_pos,
        angular_bound=safe_ang,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
        regularity_certified=reg_ok,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=bool(patches),
        reason=reason,
    )
    return BRepSweepResult(
        status=result_status,
        reason=reason,
        model=None,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
    )


@checked
def brep_sweep(
    profile: SectionInput,
    spine: SpineSegmentInput | Sequence[SpineSegmentInput],
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    spec: BRepSweepSpec | None = None,
    guide_rail: SpineSegmentInput | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-sweep",
) -> BRepSweepResult:
    """Construct a certified single-rail, bi-rail, or piecewise-spine swept B-Rep model."""
    spec_ = BRepSweepSpec() if spec is None else spec
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id must be a non-empty string.")

    profile_2d, is_closed_profile = _coerce_profile_2d(profile)
    if spec_.capped and not is_closed_profile:
        return BRepSweepResult(
            status="unsupported",
            reason="Sweep with capped=True requires a closed profile curve.",
        )

    segments = _normalize_spine_segments(spine)
    guide_seg = None if guide_rail is None else _parse_spine_segment(guide_rail)
    if spec_.frame == "guide_normal" and guide_seg is None:
        return BRepSweepResult(
            status="unsupported",
            reason="SweepFrameMode 'guide_normal' requires a guide_rail curve.",
        )

    p_first, d_first, _ = segments[0].evaluate_jet(0.0)
    p_last, d_last, _ = segments[-1].evaluate_jet(1.0)
    scale_sp = max(1.0, float(binary64_norm(p_first)), float(binary64_norm(p_last)))
    is_closed_spine = float(binary64_norm(p_first - p_last)) <= 1.0e-7 * scale_sp
    if is_closed_spine and spec_.end_scale != 1.0:
        return BRepSweepResult(
            status="unsupported",
            reason="Closed-spine sweep requires end_scale == 1.0 so start and end profiles coincide.",
        )
    if is_closed_spine and (
        abs(spec_.twist_radians - round(spec_.twist_radians / _TWO_PI) * _TWO_PI) > 1.0e-6
    ):
        return BRepSweepResult(
            status="unsupported",
            reason="Closed-spine sweep requires twist_radians to be an integer multiple of 2*pi.",
        )

    close_angle = 0.0
    if is_closed_spine:
        nf = float(binary64_norm(d_first))
        nl = float(binary64_norm(d_last))
        if nf > 1.0e-12 and nl > 1.0e-12:
            close_angle = acos(
                float(np.clip(binary64_dot(d_last / nl, d_first / nf), -1.0, 1.0))
            )

    policy = spec_.approximation_policy
    policy_id = _EXACT_SWEEP_POLICY_ID if policy is None else policy.policy_id
    fixed_dir_np = (
        None
        if spec_.fixed_direction is None
        else np.asarray(spec_.fixed_direction, dtype=np.float64)
    )

    has_corners = len(segments) > 1 or (is_closed_spine and close_angle > 1.0e-8)
    raw_lengths = [seg.arc_length() for seg in segments]
    if float(sum(raw_lengths)) <= 0.0:
        return BRepSweepResult(
            status="unresolved", reason="Sweep spine has zero arc length."
        )
    raw_cum_s = [0.0]
    for length in raw_lengths:
        raw_cum_s.append(raw_cum_s[-1] + length / float(sum(raw_lengths)))

    holonomy = 0.0
    if is_closed_spine:
        try:
            holonomy, hol_err = _compute_closed_spine_holonomy(
                segments, raw_cum_s, spec_, fixed_dir_np, guide_seg
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if hol_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, hol_err)
        if spec_.frame != "rotation_minimizing" and abs(holonomy) > 1.0e-6:
            return _sweep_refusal_result(
                spec_.spec_id,
                policy_id,
                f"Closed-spine {spec_.frame} frame has nonzero closing holonomy ({holonomy:.3e} rad).",
            )
    effective_twist = (
        spec_.twist_radians - holonomy
        if is_closed_spine and spec_.frame == "rotation_minimizing"
        else spec_.twist_radians
    )
    if abs(effective_twist) <= 1.0e-12:
        effective_twist = 0.0

    is_exact_linear = (
        all(
            seg.is_straight
            and (spec_.end_scale == 1.0 or _segment_is_exact_affine_straight(seg))
            for seg in segments
        )
        and abs(effective_twist) == 0.0
        and guide_seg is None
        and spec_.frame != "frenet"
        and (not has_corners or spec_.corner_mode == "miter")
        and profile_2d.conversion_error == 0.0
    )
    policy_refusal = _check_sweep_policy(spec_, is_exact_linear)
    if policy_refusal is not None:
        return policy_refusal

    active_segments = segments
    use_miter = False
    if has_corners:
        match spec_.corner_mode:
            case "miter":
                use_miter = True
            case "round":
                prof_rad = float(
                    np.max(np.linalg.norm(profile_2d.control_points_float(), axis=-1))
                )
                active_segments, round_err = _expand_round_corners(
                    segments, prof_rad, closed_spine=is_closed_spine
                )
                if round_err:
                    return _sweep_refusal_result(spec_.spec_id, policy_id, round_err)
            case _ as unreachable:
                assert_never(unreachable)

    seg_lengths = [seg.arc_length() for seg in active_segments]
    total_length = float(sum(seg_lengths))
    if total_length <= 0.0:
        return BRepSweepResult(
            status="unresolved", reason="Sweep spine has zero arc length."
        )
    cum_s = [0.0]
    for length in seg_lengths:
        cum_s.append(cum_s[-1] + length / total_length)

    # Recompute exact RMF holonomy on expanded round-corner loop if closed.
    if (
        is_closed_spine
        and active_segments is not segments
        and spec_.frame == "rotation_minimizing"
    ):
        try:
            holonomy, hol_err = _compute_closed_spine_holonomy(
                active_segments, cum_s, spec_, fixed_dir_np, guide_seg
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if hol_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, hol_err)
        effective_twist = spec_.twist_radians - holonomy
        if abs(effective_twist) <= 1.0e-12:
            effective_twist = 0.0

    miter_interfaces: dict[int, _ExactCurve] = {}
    if use_miter:
        try:
            miter_interfaces, miter_err = _precompute_miter_interfaces(
                profile_2d,
                active_segments,
                cum_s,
                spec_,
                fixed_dir_np,
                guide_seg,
                closed_spine=is_closed_spine,
                effective_twist=effective_twist,
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if miter_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, miter_err)

    surfaces: list[_ExactSurface] = []
    start_cap_frame: _ExactPlaneFrame | None = None
    end_cap_frame: _ExactPlaneFrame | None = None
    max_pos_bound = 0.0
    max_ang_bound = 0.0
    prev_end_section: _ExactCurve | None = None
    carry_e1: np.ndarray | None = None
    carry_tangent: np.ndarray | None = None
    num_active = len(active_segments)

    for k, seg in enumerate(active_segments):
        if k == 0 and is_closed_spine and (num_active - 1) in miter_interfaces:
            p_start = miter_interfaces[num_active - 1]
        else:
            p_start = miter_interfaces.get(k - 1, prev_end_section)
        p_end = miter_interfaces.get(k)
        if is_closed_spine and k == num_active - 1 and p_end is None and surfaces:
            p_end = surfaces[0].u_isoparametric(0)
        close_single = is_closed_spine and num_active == 1 and p_end is None
        try:
            seg_spec = _SweepSegmentSpec(
                profile_2d=profile_2d,
                segment=seg,
                frame_mode=spec_.frame,
                fixed_direction=fixed_dir_np,
                guide_segment=guide_seg,
                guide_s0=cum_s[k],
                guide_s1=cum_s[k + 1],
                s_global_start=cum_s[k],
                s_global_end=cum_s[k + 1],
                twist_radians=effective_twist,
                end_scale=spec_.end_scale,
            )
            surf_k, f0_k, f1_k, end_e1, end_tan, pos_b, ang_b, err_k = (
                _sweep_single_segment_surface(
                    seg_spec,
                    carry_e1=carry_e1 if spec_.frame == "rotation_minimizing" else None,
                    carry_tangent=(
                        carry_tangent if spec_.frame == "rotation_minimizing" else None
                    ),
                    pinned_start=p_start,
                    pinned_end=p_end,
                    close_seam=close_single,
                    policy=policy,
                )
            )
        except (_CollocationError, _SweepCornerError) as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if surf_k is None:
            ev_stat: LoftSweepRefusalEvidenceStatus = (
                "refused"
                if any(
                    tok in err_k
                    for tok in (
                        "undefined",
                        "parallel",
                        "collinear",
                        "cusp",
                        "inflection",
                        "reverses",
                        "C0",
                        "C2",
                    )
                )
                else "unresolved"
            )
            return _sweep_refusal_result(
                spec_.spec_id,
                policy_id,
                err_k,
                evidence_status=ev_stat,
                pos_bound=pos_b,
                ang_bound=ang_b,
            )
        start_cap_frame = f0_k if k == 0 else start_cap_frame
        end_cap_frame = f1_k if k == num_active - 1 else end_cap_frame
        surfaces.append(surf_k)
        prev_end_section = surf_k.u_isoparametric(surf_k.num_v - 1)
        carry_e1, carry_tangent = end_e1, end_tan
        max_pos_bound = max(max_pos_bound, pos_b)
        max_ang_bound = max(max_ang_bound, ang_b)

    if profile_2d.conversion_error > 0.0:
        scaled_conv = siv_mul(
            (profile_2d.conversion_error, profile_2d.conversion_error),
            (max(1.0, spec_.end_scale), max(1.0, spec_.end_scale)),
        )[1]
        max_pos_bound = siv_add(
            (max_pos_bound, max_pos_bound), (scaled_conv, scaled_conv)
        )[1]

    patches = tuple(surf.to_bspline_patch() for surf in surfaces)
    reg_ok, min_jac_lo, reg_reason = _certify_patch_sequence_regularity(patches)
    if not reg_ok:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            reg_reason,
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
        )

    nsi_ok, nsi_confirmed, nsi_reason = certify_bspline_patches_embedding(
        patches,
        closed_u=is_closed_profile,
        closed_v=is_closed_spine,
        strip_chain=True,
    )
    if nsi_confirmed:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            nsi_reason,
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )

    model, patches, asm_reason = _assemble_brep_from_surfaces(
        surfaces,
        coordinate_contract=coordinate_contract,
        closed_section=is_closed_profile,
        capped=spec_.capped,
        closed_spine=is_closed_spine,
        start_cap_hint=(
            None if start_cap_frame is None else (start_cap_frame, profile_2d)
        ),
        end_cap_hint=None if end_cap_frame is None else (end_cap_frame, profile_2d),
        tessellation=tessellation,
        source_id=source_id,
        face_tag_prefix="sweep",
    )
    if model is None:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            asm_reason,
            result_status="unsupported",
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )

    ev = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_sweep",
        source_revisions=(spec_.spec_id,),
        target_revision=model.model_id,
        policy_id=policy_id,
        position_bound=max_pos_bound,
        angular_bound=max_ang_bound,
        minimum_jacobian_lower_bound=min_jac_lo,
        regularity_certified=True,
        non_self_intersection_certified=nsi_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    if policy is not None and not ev.within_policy(policy):
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            "Certified sweep approximation evidence does not satisfy all policy tolerances or proofs.",
            evidence_status="unresolved",
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )
    return BRepSweepResult(
        status="certified",
        reason="",
        model=model,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo,
    )


__all__ = [
    "BRepSweepResult",
    "BRepSweepSpec",
    "brep_sweep",
]
