#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Exact sheet-metal flange construction and developable flat-pattern unfolding."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, positive_finite_float
from ...typing import as_array, checked, Float64, parse
from .._cad_revision import (
    AssociationCoverageEvidence,
    AssociationGraph,
    OccurrenceCorrespondence,
    OccurrenceCorrespondenceTransaction,
)
from ._assembly import BRepAssemblyGraph
from ._constructors import (
    _Builder,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ._measure import brep_mass_properties
from ._model import (
    _certify_edge_face_gap_bounds,
    _certify_edge_vertex_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from ._partition import (
    _assembly_namespace_occurrence_id,
    _entity_text,
    cad_revision_from_brep_model,
)
from ._patches import (
    CircleCurve,
    ConePatch,
    ConicParameterRoot,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)


SheetMetalReliefKind: TypeAlias = Literal["none", "miter", "rectangular"]
SheetMetalBendAllowanceMode: TypeAlias = Literal["k_factor"]
SheetMetalBendDirection: TypeAlias = Literal["up", "down"]

type _Vec3F = tuple[Fraction, Fraction, Fraction]
type _Vec2F = tuple[Fraction, Fraction]
type _Pt2 = tuple[float, float]
type _Seg2 = tuple[_Pt2, _Pt2]

_ZERO_F = Fraction(0)
_ONE_F = Fraction(1)
_NORMAL_TOL = 1.0e-6
_LENGTH_TOL = 1.0e-6
_AREA_CERT_TOL = 1.0e-12


# ---------------------------------------------------------------------------
# Scalar validation and exact rational vector algebra


def _exact_real(value: float | Fraction, name: str, /) -> tuple[float, Fraction]:
    if isinstance(value, bool) or not isinstance(value, (Real, Fraction)):
        raise TypeError(f"{name} must be a real scalar.")
    if isinstance(value, Fraction):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite.")
        return numeric, value
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")
    return numeric, Fraction.from_float(numeric)


def _positive_exact(value: float | Fraction, name: str, /) -> tuple[float, Fraction]:
    numeric, exact = _exact_real(value, name)
    if exact <= 0 or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return numeric, exact


def _nonnegative_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return numeric


def _add3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale3(factor: Fraction, vector: _Vec3F, /) -> _Vec3F:
    return (factor * vector[0], factor * vector[1], factor * vector[2])


def _dot3(a: _Vec3F, b: _Vec3F, /) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _to_f3(vector: _Vec3F, /) -> tuple[float, float, float]:
    return (float(vector[0]), float(vector[1]), float(vector[2]))


def _to_f2(vector: _Vec2F, /) -> _Pt2:
    return (float(vector[0]), float(vector[1]))


def _to_np3(vector: _Vec3F, /) -> np.ndarray:
    return np.asarray(_to_f3(vector), dtype=np.float64)


def _exact3_from_array(values: np.ndarray, /) -> _Vec3F:
    return (
        Fraction.from_float(float(values[0])),
        Fraction.from_float(float(values[1])),
        Fraction.from_float(float(values[2])),
    )


def _fraction_sqrt_exact(value: Fraction, /) -> Fraction | None:
    if value < 0:
        return None
    num_root = math.isqrt(value.numerator)
    den_root = math.isqrt(value.denominator)
    if (
        num_root * num_root == value.numerator
        and den_root * den_root == value.denominator
    ):
        return Fraction(num_root, den_root)
    return None


def _rational_cos_sin(angle: float, /) -> tuple[Fraction, Fraction]:
    """Exact rational unit direction (cos, sin) matching ``angle`` in (0, pi)."""
    if abs(angle - 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, _ONE_F
    half_tan = math.tan(0.5 * angle)
    t_exact = Fraction.from_float(half_tan).limit_denominator(10**9)
    if t_exact <= 0:
        t_exact = Fraction.from_float(half_tan)
    denom = _ONE_F + t_exact * t_exact
    return (_ONE_F - t_exact * t_exact) / denom, (2 * t_exact) / denom


def _rational_unit_angle(angle: float, /) -> tuple[Fraction, Fraction]:
    """Exact rational (cos, sin) on the unit circle for any angle."""
    a = math.atan2(math.sin(angle), math.cos(angle))
    if abs(a) <= 1.0e-15:
        return _ONE_F, _ZERO_F
    if abs(abs(a) - math.pi) <= 1.0e-15:
        return Fraction(-1), _ZERO_F
    if abs(a - 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, _ONE_F
    if abs(a + 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, Fraction(-1)
    if abs(a) > 0.5 * math.pi:
        shifted = a - math.pi if a > 0.0 else a + math.pi
        c_s, s_s = _rational_unit_angle(shifted)
        return -c_s, -s_s
    half_tan = math.tan(0.5 * a)
    t_ex = Fraction.from_float(half_tan).limit_denominator(10**9)
    denom = _ONE_F + t_ex * t_ex
    return (_ONE_F - t_ex * t_ex) / denom, (2 * t_ex) / denom


def _cayley_rational_rotation(matrix: np.ndarray, /) -> tuple[_Vec3F, _Vec3F, _Vec3F]:
    """Approximate an SO(3) matrix by an exact rational orthogonal matrix in SO(3, Q)."""
    flips = (
        np.diag((1.0, 1.0, 1.0)),
        np.diag((1.0, -1.0, -1.0)),
        np.diag((-1.0, 1.0, -1.0)),
        np.diag((-1.0, -1.0, 1.0)),
    )
    best_flip = max(flips, key=lambda diag: float(np.trace(diag @ matrix)))
    r_mat = best_flip @ matrix
    identity = np.eye(3, dtype=np.float64)
    skew = np.linalg.solve(identity + r_mat, identity - r_mat)
    skew = 0.5 * (skew - skew.T)
    ax = Fraction.from_float(float(skew[2, 1])).limit_denominator(10**7)
    ay = Fraction.from_float(float(skew[0, 2])).limit_denominator(10**7)
    az = Fraction.from_float(float(skew[1, 0])).limit_denominator(10**7)
    denom = _ONE_F + ax * ax + ay * ay + az * az
    q_rows: tuple[_Vec3F, _Vec3F, _Vec3F] = (
        (
            (_ONE_F + ax * ax - ay * ay - az * az) / denom,
            (2 * (ax * ay + az)) / denom,
            (2 * (ax * az - ay)) / denom,
        ),
        (
            (2 * (ax * ay - az)) / denom,
            (_ONE_F - ax * ax + ay * ay - az * az) / denom,
            (2 * (ay * az + ax)) / denom,
        ),
        (
            (2 * (ax * az + ay)) / denom,
            (2 * (ay * az - ax)) / denom,
            (_ONE_F - ax * ax - ay * ay + az * az) / denom,
        ),
    )
    signs = tuple(Fraction(int(best_flip[i, i])) for i in range(3))
    rows = tuple(
        (signs[r] * q_rows[r][0], signs[r] * q_rows[r][1], signs[r] * q_rows[r][2])
        for r in range(3)
    )
    return (
        (rows[0][0], rows[1][0], rows[2][0]),
        (rows[0][1], rows[1][1], rows[2][1]),
        (rows[0][2], rows[1][2], rows[2][2]),
    )


def _exact_orthonormal_frame(
    u_vec: _Vec3F, v_vec: _Vec3F, n_vec: _Vec3F, /
) -> tuple[_Vec3F, _Vec3F, _Vec3F]:
    """Build an exact right-handed rational orthonormal frame (u, v, n) in SO(3, Q)."""
    n_len = _fraction_sqrt_exact(_dot3(n_vec, n_vec))
    v_len = _fraction_sqrt_exact(_dot3(v_vec, v_vec))
    if n_len is not None and v_len is not None and n_len > 0 and v_len > 0:
        n_unit = _scale3(_ONE_F / n_len, n_vec)
        v_unit = _scale3(_ONE_F / v_len, v_vec)
        if _dot3(n_unit, v_unit) == 0:
            u_unit = _cross3(v_unit, n_unit)
            if _dot3(u_unit, u_vec) < 0:
                v_unit = _scale3(Fraction(-1), v_unit)
                u_unit = _scale3(Fraction(-1), u_unit)
            return u_unit, v_unit, n_unit
    n_f = _to_np3(n_vec)
    n_f = n_f / float(np.linalg.norm(n_f))
    v_f = _to_np3(v_vec)
    v_f = v_f - float(np.dot(v_f, n_f)) * n_f
    v_f = v_f / float(np.linalg.norm(v_f))
    u_f = np.cross(v_f, n_f)
    if float(np.dot(u_f, _to_np3(u_vec))) < 0.0:
        v_f = -v_f
        u_f = -u_f
    return _cayley_rational_rotation(np.column_stack((u_f, v_f, n_f)))


def _line3(start: _Vec3F, end: _Vec3F, /) -> LineCurve:
    direction = _sub3(end, start)
    return LineCurve(
        _to_f3(start),
        _to_f3(direction),
        origin_exact=start,
        direction_exact=direction,
    )


def _line2(start: _Vec2F, end: _Vec2F, /) -> LineCurve:
    direction = (end[0] - start[0], end[1] - start[1])
    return LineCurve(
        _to_f2(start),
        _to_f2(direction),
        origin_exact=start,
        direction_exact=direction,
    )


def _solve_plane_uv_exact(
    origin: _Vec3F, first: _Vec3F, second: _Vec3F, point: _Vec3F, /
) -> _Vec2F:
    delta = _sub3(point, origin)
    g00 = _dot3(first, first)
    g01 = _dot3(first, second)
    g11 = _dot3(second, second)
    det = g00 * g11 - g01 * g01
    if det == 0:
        raise ValueError("Degenerate plane basis during exact chart projection.")
    r0 = _dot3(delta, first)
    r1 = _dot3(delta, second)
    return ((r0 * g11 - r1 * g01) / det, (g00 * r1 - g01 * r0) / det)


def _plane_pcurve_for_edge(
    patch_origin: _Vec3F,
    patch_first: _Vec3F,
    patch_second: _Vec3F,
    start_point: _Vec3F,
    end_point: _Vec3F,
    first_param: float,
    last_param: float,
    /,
) -> LineCurve:
    uv0 = _solve_plane_uv_exact(patch_origin, patch_first, patch_second, start_point)
    uv1 = _solve_plane_uv_exact(patch_origin, patch_first, patch_second, end_point)
    t0 = Fraction.from_float(first_param)
    t1 = Fraction.from_float(last_param)
    dt = t1 - t0
    du = (uv1[0] - uv0[0]) / dt
    dv = (uv1[1] - uv0[1]) / dt
    orig = (uv0[0] - t0 * du, uv0[1] - t0 * dv)
    return LineCurve(
        _to_f2(orig),
        _to_f2((du, dv)),
        origin_exact=orig,
        direction_exact=(du, dv),
    )


# ---------------------------------------------------------------------------
# Public Contracts


def _validate_relief_parameters(
    relief: SheetMetalReliefKind,
    relief_width: float,
    relief_depth: float,
    miter_angle: float,
    /,
) -> None:
    if miter_angle >= 0.5 * math.pi:
        raise ValueError("miter_angle must lie in [0, pi/2) radians.")
    match relief:
        case "none":
            if relief_width != 0.0 or relief_depth != 0.0:
                raise ValueError(
                    "relief_width and relief_depth must be zero when relief is 'none'."
                )
            if miter_angle != 0.0:
                raise ValueError("miter_angle must be zero when relief is 'none'.")
        case "miter":
            if relief_width != 0.0 or relief_depth != 0.0:
                raise ValueError(
                    "relief_width and relief_depth must be zero when relief is 'miter'."
                )
            if miter_angle <= 0.0:
                raise ValueError(
                    "miter_angle must be strictly positive when relief is 'miter'."
                )
        case "rectangular":
            if relief_width <= 0.0 or relief_depth <= 0.0:
                raise ValueError(
                    "relief_width and relief_depth must be strictly positive when "
                    "relief is 'rectangular'."
                )
            if miter_angle != 0.0:
                raise ValueError("miter_angle must be zero when relief is 'rectangular'.")
        case _ as unreachable:
            assert_never(unreachable)


@final
class SheetMetalBendSpec(StrictModule, NonTrainableState):
    """Immutable geometric and bend-allowance specification for a sheet-metal flange."""

    thickness: float = eqx.field(static=True)
    thickness_exact: Fraction = eqx.field(static=True)
    inner_radius: float = eqx.field(static=True)
    inner_radius_exact: Fraction = eqx.field(static=True)
    k_factor: float = eqx.field(static=True)
    k_factor_exact: Fraction = eqx.field(static=True)
    bend_angle: float = eqx.field(static=True)
    flange_length: float = eqx.field(static=True)
    flange_length_exact: Fraction = eqx.field(static=True)
    allowance_mode: SheetMetalBendAllowanceMode = eqx.field(static=True)
    relief: SheetMetalReliefKind = eqx.field(static=True)
    relief_width: float = eqx.field(static=True)
    relief_depth: float = eqx.field(static=True)
    miter_angle: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        thickness: float | Fraction,
        inner_radius: float | Fraction,
        flange_length: float | Fraction,
        bend_angle: float = 0.5 * math.pi,
        k_factor: float | Fraction = 0.4,
        allowance_mode: SheetMetalBendAllowanceMode = "k_factor",
        relief: SheetMetalReliefKind = "none",
        relief_width: float = 0.0,
        relief_depth: float = 0.0,
        miter_angle: float = 0.0,
    ) -> None:
        t_val, t_ex = _positive_exact(thickness, "thickness")
        r_val, r_ex = _positive_exact(inner_radius, "inner_radius")
        l_val, l_ex = _positive_exact(flange_length, "flange_length")
        k_val, k_ex = _exact_real(k_factor, "k_factor")
        if not (_ZERO_F < k_ex < _ONE_F) or not (0.0 < k_val < 1.0):
            raise ValueError("k_factor must lie strictly in (0.0, 1.0).")
        if isinstance(bend_angle, bool) or not isinstance(bend_angle, Real):
            raise TypeError("bend_angle must be a real scalar in radians.")
        angle_val = float(bend_angle)
        if not math.isfinite(angle_val) or not (0.0 < angle_val < math.pi):
            raise ValueError("bend_angle must lie strictly in (0, pi) radians.")
        mode_ = parse(allowance_mode, SheetMetalBendAllowanceMode, "allowance_mode")
        relief_ = parse(relief, SheetMetalReliefKind, "relief")
        rw_val = _nonnegative_float(relief_width, "relief_width")
        rd_val = _nonnegative_float(relief_depth, "relief_depth")
        miter_val = _nonnegative_float(miter_angle, "miter_angle")
        _validate_relief_parameters(relief_, rw_val, rd_val, miter_val)
        self.thickness = t_val
        self.thickness_exact = t_ex
        self.inner_radius = r_val
        self.inner_radius_exact = r_ex
        self.k_factor = k_val
        self.k_factor_exact = k_ex
        self.bend_angle = angle_val
        self.flange_length = l_val
        self.flange_length_exact = l_ex
        self.allowance_mode = mode_
        self.relief = relief_
        self.relief_width = rw_val
        self.relief_depth = rd_val
        self.miter_angle = miter_val
        self.spec_id = canonical_fingerprint(
            {
                "kind": "sheet-metal-bend-spec",
                "thickness": (t_ex.numerator, t_ex.denominator),
                "inner_radius": (r_ex.numerator, r_ex.denominator),
                "k_factor": (k_ex.numerator, k_ex.denominator),
                "bend_angle": angle_val,
                "flange_length": (l_ex.numerator, l_ex.denominator),
                "allowance_mode": mode_,
                "relief": relief_,
                "relief_width": rw_val,
                "relief_depth": rd_val,
                "miter_angle": miter_val,
            }
        )

    @property
    def outer_radius(self) -> float:
        return float(self.inner_radius_exact + self.thickness_exact)

    @property
    def neutral_radius(self) -> float:
        return float(self.inner_radius_exact + self.k_factor_exact * self.thickness_exact)

    @property
    def bend_allowance(self) -> float:
        return self.neutral_radius * self.bend_angle


@final
class SheetMetalBendLine(StrictModule, NonTrainableState):
    """Exact bend provenance and flat-pattern centerline coordinates."""

    __strict_contract__ = True

    bend_index: int = eqx.field(static=True)
    inner_face_id: BRepEntityId = eqx.field(static=True)
    outer_face_id: BRepEntityId = eqx.field(static=True)
    inner_radius: float = eqx.field(static=True)
    outer_radius: float = eqx.field(static=True)
    neutral_radius: float = eqx.field(static=True)
    bend_angle: float = eqx.field(static=True)
    bend_allowance: float = eqx.field(static=True)
    flat_start: Float64[Literal[2]]
    flat_end: Float64[Literal[2]]
    bend_direction: SheetMetalBendDirection = eqx.field(static=True)

    def __init__(
        self,
        *,
        bend_index: int,
        inner_face_id: BRepEntityId,
        outer_face_id: BRepEntityId,
        inner_radius: float,
        outer_radius: float,
        neutral_radius: float,
        bend_angle: float,
        bend_allowance: float,
        flat_start: ArrayLike,
        flat_end: ArrayLike,
        bend_direction: SheetMetalBendDirection,
    ) -> None:
        if isinstance(bend_index, bool) or not isinstance(bend_index, Integral):
            raise TypeError("bend_index must be a nonnegative integer.")
        index_ = int(bend_index)
        if index_ < 0:
            raise ValueError("bend_index must be nonnegative.")
        if not isinstance(inner_face_id, BRepEntityId) or inner_face_id.kind != "face":
            raise TypeError("inner_face_id must be a face BRepEntityId.")
        if not isinstance(outer_face_id, BRepEntityId) or outer_face_id.kind != "face":
            raise TypeError("outer_face_id must be a face BRepEntityId.")
        r_in = positive_finite_float(inner_radius, "inner_radius")
        r_out = positive_finite_float(outer_radius, "outer_radius")
        r_neu = positive_finite_float(neutral_radius, "neutral_radius")
        if r_out <= r_in:
            raise ValueError("outer_radius must exceed inner_radius.")
        if not (r_in < r_neu < r_out):
            raise ValueError(
                "neutral_radius must lie strictly between inner and outer radii."
            )
        angle = positive_finite_float(bend_angle, "bend_angle")
        if angle >= math.pi:
            raise ValueError("bend_angle must lie strictly in (0, pi).")
        allowance = positive_finite_float(bend_allowance, "bend_allowance")
        direction = parse(bend_direction, SheetMetalBendDirection, "bend_direction")
        start_arr = as_array(flat_start, Float64[Literal[2]], "flat_start")
        end_arr = as_array(flat_end, Float64[Literal[2]], "flat_end")
        start_host = np.asarray(start_arr, dtype=np.float64)
        end_host = np.asarray(end_arr, dtype=np.float64)
        if not np.all(np.isfinite(start_host)) or not np.all(np.isfinite(end_host)):
            raise ValueError("flat_start and flat_end must be finite 2D points.")
        if float(np.linalg.norm(end_host - start_host)) <= 0.0:
            raise ValueError("flat_start and flat_end must be distinct.")
        self.bend_index = index_
        self.inner_face_id = inner_face_id
        self.outer_face_id = outer_face_id
        self.inner_radius = r_in
        self.outer_radius = r_out
        self.neutral_radius = r_neu
        self.bend_angle = angle
        self.bend_allowance = allowance
        self.flat_start = start_arr
        self.flat_end = end_arr
        self.bend_direction = direction


def _entity_tuple(entity: BRepEntityId, /) -> tuple[str, str, int]:
    return (entity.source_id, entity.source_revision, entity.index)


def _bend_line_payload(line: SheetMetalBendLine, /) -> dict[str, object]:
    return {
        "bend_index": line.bend_index,
        "inner_face_id": _entity_tuple(line.inner_face_id),
        "outer_face_id": _entity_tuple(line.outer_face_id),
        "inner_radius": line.inner_radius,
        "outer_radius": line.outer_radius,
        "neutral_radius": line.neutral_radius,
        "bend_angle": line.bend_angle,
        "bend_allowance": line.bend_allowance,
        "flat_start": array_tree_fingerprint(line.flat_start),
        "flat_end": array_tree_fingerprint(line.flat_end),
        "bend_direction": line.bend_direction,
    }


@final
class SheetMetalFlangeResult(StrictModule):
    """Certified sheet-metal solid after adding one cylindrical bend and planar flange."""

    model: BRepModel
    source_model_id: str = eqx.field(static=True)
    base_face_id: BRepEntityId = eqx.field(static=True)
    bend_edge_id: BRepEntityId = eqx.field(static=True)
    bend_line: SheetMetalBendLine
    association_graph: AssociationGraph = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        model: BRepModel,
        source_model_id: str,
        base_face_id: BRepEntityId,
        bend_edge_id: BRepEntityId,
        bend_line: SheetMetalBendLine,
        association_graph: AssociationGraph,
    ) -> None:
        if not isinstance(model, BRepModel):
            raise TypeError("SheetMetalFlangeResult.model must be a BRepModel.")
        source_id_ = canonical_identifier(source_model_id, "source_model_id")
        if not isinstance(base_face_id, BRepEntityId) or base_face_id.kind != "face":
            raise TypeError("base_face_id must be a face BRepEntityId.")
        if not isinstance(bend_edge_id, BRepEntityId) or bend_edge_id.kind != "edge":
            raise TypeError("bend_edge_id must be an edge BRepEntityId.")
        if not isinstance(bend_line, SheetMetalBendLine):
            raise TypeError("bend_line must be a SheetMetalBendLine.")
        if not isinstance(association_graph, AssociationGraph):
            raise TypeError("association_graph must be an AssociationGraph.")
        self.model = model
        self.source_model_id = source_id_
        self.base_face_id = base_face_id
        self.bend_edge_id = bend_edge_id
        self.bend_line = bend_line
        self.association_graph = association_graph
        self.result_id = canonical_fingerprint(
            {
                "kind": "sheet-metal-flange-result",
                "model_id": model.model_id,
                "source_model_id": source_id_,
                "base_face_id": _entity_tuple(base_face_id),
                "bend_edge_id": _entity_tuple(bend_edge_id),
                "bend_line": _bend_line_payload(bend_line),
                "association_graph_id": association_graph.graph_id,
            }
        )


@final
class SheetMetalUnfoldResult(StrictModule):
    """Exact flat-pattern solid and independently certified neutral-area parity."""

    flat_model: BRepModel
    source_model_id: str = eqx.field(static=True)
    stationary_face_id: BRepEntityId = eqx.field(static=True)
    thickness: float = eqx.field(static=True)
    k_factor: float = eqx.field(static=True)
    bend_lines: tuple[SheetMetalBendLine, ...]
    flat_area: float = eqx.field(static=True)
    folded_neutral_area: float = eqx.field(static=True)
    area_relative_error: float = eqx.field(static=True)
    flat_volume: float = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        flat_model: BRepModel,
        source_model_id: str,
        stationary_face_id: BRepEntityId,
        thickness: float,
        k_factor: float,
        bend_lines: tuple[SheetMetalBendLine, ...],
        flat_area: float,
        folded_neutral_area: float,
        area_relative_error: float,
        flat_volume: float,
    ) -> None:
        if not isinstance(flat_model, BRepModel):
            raise TypeError("SheetMetalUnfoldResult.flat_model must be a BRepModel.")
        source_id_ = canonical_identifier(source_model_id, "source_model_id")
        if (
            not isinstance(stationary_face_id, BRepEntityId)
            or stationary_face_id.kind != "face"
        ):
            raise TypeError("stationary_face_id must be a face BRepEntityId.")
        thickness_ = positive_finite_float(thickness, "thickness")
        k_val, _ = _exact_real(k_factor, "k_factor")
        if not (0.0 < k_val < 1.0):
            raise ValueError("k_factor must lie strictly in (0.0, 1.0).")
        lines = tuple(bend_lines)
        if any(not isinstance(line, SheetMetalBendLine) for line in lines):
            raise TypeError("bend_lines must contain SheetMetalBendLine values.")
        flat_area_ = positive_finite_float(flat_area, "flat_area")
        folded_area_ = positive_finite_float(folded_neutral_area, "folded_neutral_area")
        rel_err = _nonnegative_float(area_relative_error, "area_relative_error")
        if rel_err > _AREA_CERT_TOL:
            raise ValueError(
                f"Unfolded area parity violated: relative error {rel_err:.3e} "
                f"exceeds {_AREA_CERT_TOL:.1e}."
            )
        flat_vol_ = positive_finite_float(flat_volume, "flat_volume")
        self.flat_model = flat_model
        self.source_model_id = source_id_
        self.stationary_face_id = stationary_face_id
        self.thickness = thickness_
        self.k_factor = k_val
        self.bend_lines = lines
        self.flat_area = flat_area_
        self.folded_neutral_area = folded_area_
        self.area_relative_error = rel_err
        self.flat_volume = flat_vol_
        self.result_id = canonical_fingerprint(
            {
                "kind": "sheet-metal-unfold-result",
                "flat_model_id": flat_model.model_id,
                "source_model_id": source_id_,
                "stationary_face_id": _entity_tuple(stationary_face_id),
                "thickness": thickness_,
                "k_factor": k_val,
                "bend_lines": tuple(_bend_line_payload(line) for line in lines),
                "flat_area": flat_area_,
                "folded_neutral_area": folded_area_,
                "area_relative_error": rel_err,
                "flat_volume": flat_vol_,
            }
        )


# ---------------------------------------------------------------------------
# B-Rep Topology & Geometry Inspection Helpers


def _require_single_closed_solid(model: BRepModel, operation: str, /) -> None:
    if model.topology.num_solids != 1 or len(model.geometry.shell_faces) != 1:
        raise ValueError(f"{operation} requires a single closed sheet-metal solid.")
    if len(tuple(model.geometry.iter_occurrences())) != 1:
        raise ValueError(f"{operation} requires a single solid assembly occurrence.")


def _solid_face_sign(model: BRepModel, face_index: int, /) -> int:
    pos = model.geometry.shell_faces[0].index(face_index)
    orient_val = float(np.asarray(model.orientation, dtype=np.float64)[face_index])
    return int(round(orient_val)) * int(model.geometry.shell_orientations[0][pos])


def _vertex_exact(model: BRepModel, vertex_index: int, /) -> _Vec3F:
    exact = model.geometry.vertex_exact_points[vertex_index]
    if exact is not None:
        return exact
    return _exact3_from_array(
        np.asarray(model.geometry.vertex_points[vertex_index], dtype=np.float64)
    )


def _plane_outward_normal(model: BRepModel, face_index: int, /) -> np.ndarray:
    patch = model.patches[face_index]
    if not isinstance(patch, PlanePatch):
        raise TypeError("Expected a PlanePatch face.")
    first = np.asarray(patch.first_axis, dtype=np.float64)
    second = np.asarray(patch.second_axis, dtype=np.float64)
    cross = np.cross(first, second)
    norm = float(np.linalg.norm(cross))
    if norm <= 0.0:
        raise ValueError(f"Face {face_index} has a degenerate PlanePatch.")
    return (cross / norm) * float(_solid_face_sign(model, face_index))


def _plane_canonical_frame(
    model: BRepModel, face_index: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical right-handed (origin, x_unit, y_unit, n_out) for a PlanePatch."""
    patch = model.patches[face_index]
    if not isinstance(patch, PlanePatch):
        raise TypeError("Expected a PlanePatch face.")
    origin = np.asarray(patch.origin, dtype=np.float64)
    n_out = _plane_outward_normal(model, face_index)
    first = np.asarray(patch.first_axis, dtype=np.float64)
    x_unit = first - float(np.dot(first, n_out)) * n_out
    x_unit = x_unit / float(np.linalg.norm(x_unit))
    y_unit = np.cross(n_out, x_unit)
    y_unit = y_unit / float(np.linalg.norm(y_unit))
    return origin, x_unit, y_unit, n_out


def _face_outer_loop_vertices(model: BRepModel, face_index: int, /) -> tuple[int, ...]:
    geometry = model.geometry
    loops = geometry.face_loops[face_index]
    if not loops:
        raise ValueError(f"Face {face_index} has no boundary loop.")
    ordered: list[int] = []
    for coedge in loops[0]:
        edge = geometry.coedge_edges[coedge]
        v0, v1 = geometry.edge_vertices[edge]
        ordered.append(v0 if geometry.coedge_senses[coedge] > 0 else v1)
    return tuple(ordered)


def _face_loop_polygon_2d(
    model: BRepModel,
    face_index: int,
    origin: np.ndarray,
    x_unit: np.ndarray,
    y_unit: np.ndarray,
    /,
    *,
    loop_index: int = 0,
) -> np.ndarray:
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    vertices: list[np.ndarray] = []
    for coedge in geometry.face_loops[face_index][loop_index]:
        edge = geometry.coedge_edges[coedge]
        curve_idx = geometry.edge_curves[edge]
        if curve_idx < 0:
            raise ValueError(f"Face {face_index} contains a degenerate boundary edge.")
        if not isinstance(geometry.curves[curve_idx], (LineCurve, ExactLineCurve)):
            raise ValueError(
                f"Planar skin face {face_index} contains non-linear edge {edge}."
            )
        v0, v1 = geometry.edge_vertices[edge]
        vertex = v0 if geometry.coedge_senses[coedge] > 0 else v1
        rel = pts[vertex] - origin
        vertices.append(
            np.asarray(
                (float(np.dot(rel, x_unit)), float(np.dot(rel, y_unit))),
                dtype=np.float64,
            )
        )
    return np.asarray(vertices, dtype=np.float64)


def _polygon_signed_area_2d(vertices: np.ndarray, /) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _plane_loop_signed_area_2d(
    model: BRepModel,
    face_index: int,
    origin: np.ndarray,
    x_unit: np.ndarray,
    y_unit: np.ndarray,
    loop_index: int,
    /,
) -> float:
    """Exact Green's-theorem signed area of a planar loop with LineCurve and CircleCurve edges."""
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    n_face = np.cross(x_unit, y_unit)

    def proj2(p3: np.ndarray) -> tuple[float, float]:
        rel = p3 - origin
        return (float(np.dot(rel, x_unit)), float(np.dot(rel, y_unit)))

    area = 0.0
    for coedge in geometry.face_loops[face_index][loop_index]:
        edge = geometry.coedge_edges[coedge]
        sense = geometry.coedge_senses[coedge]
        c_idx = geometry.edge_curves[edge]
        if c_idx < 0:
            raise ValueError(f"Face {face_index} contains a degenerate boundary edge.")
        curve = geometry.curves[c_idx]
        v0, v1 = geometry.edge_vertices[edge]
        va, vb = (v0, v1) if sense > 0 else (v1, v0)
        x0, y0 = proj2(pts[va])
        x1, y1 = proj2(pts[vb])
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            area += 0.5 * (x0 * y1 - y0 * x1)
        elif isinstance(curve, CircleCurve):
            c3 = np.asarray(curve.center, dtype=np.float64)
            cx, cy = proj2(c3)
            r = float(np.asarray(curve.radius, dtype=np.float64))
            e1 = np.asarray(curve.first_axis, dtype=np.float64)
            e2 = np.asarray(curve.second_axis, dtype=np.float64)
            circle_ccw = float(np.dot(np.cross(e1, e2), n_face)) > 0.0
            dt = float(ranges[edge, 1] - ranges[edge, 0])
            dtheta = dt * (1.0 if circle_ccw else -1.0) * (1.0 if sense > 0 else -1.0)
            area += 0.5 * r * r * dtheta + 0.5 * (cx * (y1 - y0) - cy * (x1 - x0))
        else:
            raise ValueError(
                f"Planar skin face {face_index} contains unsupported curve {type(curve).__name__}."
            )
    return area


def _plane_face_area(model: BRepModel, face_index: int, /) -> float:
    origin, x_unit, y_unit, _ = _plane_canonical_frame(model, face_index)
    total = 0.0
    for loop_idx in range(len(model.geometry.face_loops[face_index])):
        signed = abs(
            _plane_loop_signed_area_2d(
                model, face_index, origin, x_unit, y_unit, loop_idx
            )
        )
        total += signed if loop_idx == 0 else -signed
    return total


def _point_in_polygon_2d(point: np.ndarray, poly: np.ndarray, /) -> bool:
    px, py = float(point[0]), float(point[1])
    count = poly.shape[0]
    inside = False
    for idx in range(count):
        x0, y0 = float(poly[idx, 0]), float(poly[idx, 1])
        x1, y1 = float(poly[(idx + 1) % count, 0]), float(poly[(idx + 1) % count, 1])
        dx, dy = x1 - x0, y1 - y0
        seg_sq = dx * dx + dy * dy
        if seg_sq > 0.0:
            t_proj = ((px - x0) * dx + (py - y0) * dy) / seg_sq
            if -1.0e-9 <= t_proj <= 1.0 + 1.0e-9:
                dist_sq = (px - (x0 + t_proj * dx)) ** 2 + (py - (y0 + t_proj * dy)) ** 2
                if dist_sq <= 1.0e-14 * max(1.0, seg_sq):
                    return True
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * dx / dy:
            inside = not inside
    return inside


def _faces_overlap_along_normal(model: BRepModel, face_a: int, face_b: int, /) -> bool:
    origin, x_unit, y_unit, _ = _plane_canonical_frame(model, face_a)
    poly_a = _face_loop_polygon_2d(model, face_a, origin, x_unit, y_unit)
    poly_b = _face_loop_polygon_2d(model, face_b, origin, x_unit, y_unit)
    if np.any(np.max(poly_a, axis=0) < np.min(poly_b, axis=0) - 1.0e-7) or np.any(
        np.max(poly_b, axis=0) < np.min(poly_a, axis=0) - 1.0e-7
    ):
        return False
    if _point_in_polygon_2d(np.mean(poly_a, axis=0), poly_b) or _point_in_polygon_2d(
        np.mean(poly_b, axis=0), poly_a
    ):
        return True
    return any(_point_in_polygon_2d(pt, poly_b) for pt in poly_a) or any(
        _point_in_polygon_2d(pt, poly_a) for pt in poly_b
    )


def _find_opposite_plane_face(
    model: BRepModel,
    face_index: int,
    expected_thickness: float | None = None,
    /,
) -> tuple[int, float]:
    if not isinstance(model.patches[face_index], PlanePatch):
        raise ValueError(f"Face {face_index} must be a PlanePatch.")
    pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    n_a = _plane_outward_normal(model, face_index)
    verts_a = _face_outer_loop_vertices(model, face_index)
    p_a = pts[verts_a[0]]
    candidates: list[tuple[float, int]] = []
    for other_idx, patch_b in enumerate(model.patches):
        if other_idx == face_index or not isinstance(patch_b, PlanePatch):
            continue
        n_b = _plane_outward_normal(model, other_idx)
        if float(np.dot(n_a, n_b)) > -1.0 + _NORMAL_TOL:
            continue
        verts_b = _face_outer_loop_vertices(model, other_idx)
        p_b = pts[verts_b[0]]
        # Measure perpendicular separation across ALL vertices of BOTH faces to
        # catch tapered plates whose normals still fall within _NORMAL_TOL.
        seps_ab = [float(np.dot(p_a - pts[vb], n_a)) for vb in verts_b]
        seps_ba = [float(np.dot(p_b - pts[va], n_b)) for va in verts_a]
        all_seps = (*seps_ab, *seps_ba)
        sep_min = min(all_seps)
        sep_max = max(all_seps)
        sep = 0.5 * (sep_min + sep_max)
        if sep_min <= _LENGTH_TOL:
            continue
        scale_t = expected_thickness if expected_thickness is not None else sep
        tol_t = _LENGTH_TOL * max(1.0, scale_t)
        if (sep_max - sep_min) > tol_t:
            continue
        if expected_thickness is not None and (
            abs(sep_min - expected_thickness) > tol_t
            or abs(sep_max - expected_thickness) > tol_t
        ):
            continue
        if _faces_overlap_along_normal(model, face_index, other_idx):
            candidates.append((sep, other_idx))
    if not candidates:
        raise ValueError(
            f"Face {face_index} has no paired parallel opposite planar face "
            "matching sheet thickness."
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    best_sep, best_face = candidates[0]
    if len(candidates) > 1 and abs(candidates[1][0] - best_sep) <= _LENGTH_TOL * max(
        1.0, best_sep
    ):
        raise ValueError(
            f"Face {face_index} has multiple ambiguous opposite planar faces "
            f"at thickness {best_sep}."
        )
    return best_face, best_sep


def _edge_incident_faces(model: BRepModel, edge_index: int, /) -> tuple[int, ...]:
    return tuple(model.topology.edge_faces[edge_index])


@dataclass(frozen=True, slots=True)
class _BoundaryWallInfo:
    base_face: int
    opp_face: int
    wall_face: int
    edge_bend: int
    edge_opp: int
    edge_left: int
    edge_right: int
    v_b0: int
    v_b1: int
    v_o0: int
    v_o1: int
    p_b0: _Vec3F
    p_b1: _Vec3F
    p_o0: _Vec3F
    p_o1: _Vec3F
    u_unit: _Vec3F
    v_unit: _Vec3F
    n_unit: _Vec3F
    width_exact: Fraction
    thickness_exact: Fraction


def _inspect_boundary_wall(
    model: BRepModel,
    base_idx: int,
    opp_idx: int,
    edge_idx: int,
    spec_thickness: float,
    /,
) -> _BoundaryWallInfo:
    geometry = model.geometry
    curve_idx = geometry.edge_curves[edge_idx]
    if curve_idx < 0 or not isinstance(
        geometry.curves[curve_idx], (LineCurve, ExactLineCurve)
    ):
        raise ValueError("bend_edge must be a straight linear edge.")
    incident = _edge_incident_faces(model, edge_idx)
    if len(incident) != 2 or base_idx not in incident:
        raise ValueError("bend_edge must lie on base_face with two incident faces.")
    wall_idx = incident[1] if incident[0] == base_idx else incident[0]
    if not isinstance(model.patches[wall_idx], PlanePatch):
        raise ValueError(
            "bend_edge must be a free boundary edge bounded by a planar thickness wall."
        )
    if (
        len(geometry.face_loops[wall_idx]) != 1
        or len(geometry.face_loops[wall_idx][0]) != 4
    ):
        raise ValueError(
            "The thickness wall adjacent to bend_edge must be a four-edge rectangle."
        )
    n_base = _plane_outward_normal(model, base_idx)
    n_wall = _plane_outward_normal(model, wall_idx)
    if abs(float(np.dot(n_base, n_wall))) > _NORMAL_TOL:
        raise ValueError(
            "The thickness wall adjacent to bend_edge must be perpendicular to base_face."
        )
    wall_edges = tuple(geometry.coedge_edges[c] for c in geometry.face_loops[wall_idx][0])
    opp_edges = set(model.topology.face_edges[opp_idx])
    opp_candidates = tuple(e for e in wall_edges if e != edge_idx and e in opp_edges)
    if len(opp_candidates) != 1:
        raise ValueError(
            "The thickness wall must connect base_face directly to its opposite sheet face."
        )
    edge_opp = opp_candidates[0]
    side_edges = tuple(e for e in wall_edges if e not in (edge_idx, edge_opp))
    if len(side_edges) != 2:
        raise ValueError("The thickness wall must have exactly two side edges.")

    v_dir_f = np.cross(n_base, n_wall)
    v_dir_f = v_dir_f / float(np.linalg.norm(v_dir_f))
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    eb0, eb1 = geometry.edge_vertices[edge_idx]
    v_b0, v_b1 = (
        (eb0, eb1) if float(np.dot(pts[eb1] - pts[eb0], v_dir_f)) >= 0.0 else (eb1, eb0)
    )

    s0_verts = geometry.edge_vertices[side_edges[0]]
    s1_verts = geometry.edge_vertices[side_edges[1]]
    if v_b0 in s0_verts and v_b1 in s1_verts:
        edge_left, edge_right = side_edges[0], side_edges[1]
    elif v_b0 in s1_verts and v_b1 in s0_verts:
        edge_left, edge_right = side_edges[1], side_edges[0]
    else:
        raise ValueError("Thickness wall side edges do not connect bend_edge endpoints.")
    left_v = geometry.edge_vertices[edge_left]
    right_v = geometry.edge_vertices[edge_right]
    v_o0 = left_v[1] if left_v[0] == v_b0 else left_v[0]
    v_o1 = right_v[1] if right_v[0] == v_b1 else right_v[0]
    if set(geometry.edge_vertices[edge_opp]) != {v_o0, v_o1}:
        raise ValueError("Opposite wall edge endpoints do not match thickness edges.")

    p_b0, p_b1 = _vertex_exact(model, v_b0), _vertex_exact(model, v_b1)
    p_o0, p_o1 = _vertex_exact(model, v_o0), _vertex_exact(model, v_o1)
    t_vec_left = _sub3(p_b0, p_o0)
    t_left = float(np.linalg.norm(_to_np3(t_vec_left)))
    t_right = float(np.linalg.norm(_to_np3(_sub3(p_b1, p_o1))))
    tol = _LENGTH_TOL * max(1.0, spec_thickness)
    if abs(t_left - spec_thickness) > tol or abs(t_right - spec_thickness) > tol:
        raise ValueError(
            f"Sheet thickness ({t_left:.6g}) does not match spec.thickness ({spec_thickness:.6g})."
        )
    v_vec = _sub3(p_b1, p_b0)
    if float(np.linalg.norm(_to_np3(v_vec))) <= _LENGTH_TOL:
        raise ValueError("bend_edge has zero length.")
    u_unit, v_unit, n_unit = _exact_orthonormal_frame(
        _exact3_from_array(n_wall), v_vec, t_vec_left
    )
    t_seam = _dot3(t_vec_left, n_unit)
    w_seam = _dot3(v_vec, v_unit)
    if t_seam <= 0 or w_seam <= 0:
        raise ValueError("Invalid frame orientation on thickness wall.")
    return _BoundaryWallInfo(
        base_face=base_idx,
        opp_face=opp_idx,
        wall_face=wall_idx,
        edge_bend=edge_idx,
        edge_opp=edge_opp,
        edge_left=edge_left,
        edge_right=edge_right,
        v_b0=v_b0,
        v_b1=v_b1,
        v_o0=v_o0,
        v_o1=v_o1,
        p_b0=p_b0,
        p_b1=p_b1,
        p_o0=p_o0,
        p_o1=p_o1,
        u_unit=u_unit,
        v_unit=v_unit,
        n_unit=n_unit,
        width_exact=w_seam,
        thickness_exact=t_seam,
    )


# ---------------------------------------------------------------------------
# AssociationGraph Builder for Flange Operations


def _build_flange_association_graph(
    source: BRepModel,
    target: BRepModel,
    face_map: dict[int, int],
    edge_map: dict[int, int],
    vertex_map: dict[int, int],
    operation: str,
    /,
) -> AssociationGraph:
    source_rev = cad_revision_from_brep_model(source)
    target_rev = cad_revision_from_brep_model(target)
    source_by_id = {occ.occurrence_id: occ for occ in source_rev.occurrences}
    target_by_id = {occ.occurrence_id: occ for occ in target_rev.occurrences}
    source_entity_occ = {
        (occ.kind, occ.entity_id): occ
        for occ in source_rev.occurrences
        if occ.kind != "assembly"
    }
    target_entity_occ = {
        (occ.kind, occ.entity_id): occ
        for occ in target_rev.occurrences
        if occ.kind != "assembly"
    }
    images: dict[str, dict[int, int]] = {
        "solid": {0: 0},
        "face": face_map,
        "edge": edge_map,
        "vertex": vertex_map,
    }
    certificate_id = canonical_fingerprint(
        {
            "kind": "native-sheet-metal-correspondence",
            "operation": operation,
            "source_model": source.model_id,
            "target_model": target.model_id,
            "images": {k: tuple(sorted(v.items())) for k, v in sorted(images.items())},
        }
    )
    correspondences: list[OccurrenceCorrespondence] = []

    def add_pair(src_occ_id: str, dst_occ_id: str, src_ent: str, dst_ent: str) -> None:
        correspondences.append(
            OccurrenceCorrespondence(
                src_occ_id,
                dst_occ_id,
                canonical_fingerprint(
                    {
                        "kind": "sheet-metal-occurrence-image",
                        "certificate": certificate_id,
                        "source": src_ent,
                        "target": dst_ent,
                    }
                ),
            )
        )

    src_ns = {occ.path for occ in source.geometry.iter_occurrences()} | {
        c.path for c in source.geometry.iter_assembly_containers()
    }
    dst_ns = {occ.path for occ in target.geometry.iter_occurrences()} | {
        c.path for c in target.geometry.iter_assembly_containers()
    }
    for path in sorted(src_ns & dst_ns):
        src_ns_id = _assembly_namespace_occurrence_id(
            source.source_id, source.source_revision, path
        )
        dst_ns_id = _assembly_namespace_occurrence_id(
            target.source_id, target.source_revision, path
        )
        if src_ns_id in source_by_id and dst_ns_id in target_by_id:
            add_pair(src_ns_id, dst_ns_id, src_ns_id, dst_ns_id)

    src_records = source.geometry.qualified_entity_incidence(
        source.source_id, source.source_revision
    )
    dst_records = target.geometry.qualified_entity_incidence(
        target.source_id, target.source_revision
    )
    dst_by_key = {
        (rec.member.kind, rec.member.index, rec.member.occurrence_path): rec.member
        for rec in dst_records
    }
    for src_entity in sorted({rec.member for rec in src_records}):
        dst_index = images[src_entity.kind].get(src_entity.index)
        if dst_index is None:
            continue
        dst_entity = dst_by_key.get(
            (src_entity.kind, dst_index, src_entity.occurrence_path)
        )
        if dst_entity is None:
            continue
        src_occ = source_entity_occ.get((src_entity.kind, _entity_text(src_entity)))
        dst_occ = target_entity_occ.get((dst_entity.kind, _entity_text(dst_entity)))
        if src_occ is not None and dst_occ is not None:
            add_pair(
                src_occ.occurrence_id,
                dst_occ.occurrence_id,
                src_occ.entity_id,
                dst_occ.entity_id,
            )

    mapped_src_ids = {edge.source_occurrence_id for edge in correspondences}
    mapped_dst_ids = {edge.target_occurrence_id for edge in correspondences}
    unresolved_src = frozenset(set(source_by_id) - mapped_src_ids)
    unresolved_dst = frozenset(set(target_by_id) - mapped_dst_ids)
    coverage = AssociationCoverageEvidence(
        len(unresolved_src) == 0,
        len(unresolved_dst) == 0,
        certificate_id,
        f"native-{operation}",
    )
    transaction = OccurrenceCorrespondenceTransaction(
        certificate_id,
        source_rev.revision_id,
        target_rev.revision_id,
        tuple(correspondences),
        unresolved_src,
        unresolved_dst,
        coverage,
    )
    return AssociationGraph(source_rev, target_rev, transaction)


# ---------------------------------------------------------------------------
# Bend + Flange Sub-Shell Builder


@dataclass(frozen=True, slots=True)
class _BendFrame:
    v_in0: int
    v_in1: int
    v_out0: int
    v_out1: int
    e_in_start: int
    e_out_start: int
    e_left_start: int
    e_right_start: int
    p_in0: _Vec3F
    p_in1: _Vec3F
    p_out0: _Vec3F
    p_out1: _Vec3F
    u_unit: _Vec3F
    v_unit: _Vec3F
    n_bend_unit: _Vec3F
    r_in_exact: Fraction
    r_out_exact: Fraction


@dataclass(frozen=True, slots=True)
class _BendWireData:
    inner_face: int
    outer_face: int
    v_in_end0: int
    v_in_end1: int
    v_out_end0: int
    v_out_end1: int
    p_in_end0: _Vec3F
    p_in_end1: _Vec3F
    p_out_end0: _Vec3F
    p_out_end1: _Vec3F
    e_in_arc0: int
    e_in_arc1: int
    e_out_arc0: int
    e_out_arc1: int
    e_in_end: int
    e_out_end: int
    tang: _Vec3F
    axis_vec: _Vec3F
    width_ex: Fraction
    angle_realized: float


@dataclass(frozen=True, slots=True)
class _FlangeWireData:
    p_in_tip0: _Vec3F
    p_out_tip0: _Vec3F
    p_in_tip1: _Vec3F
    p_out_tip1: _Vec3F
    e_in_side0: int
    e_in_side1: int
    e_out_side0: int
    e_out_side1: int
    e_tip_left: int
    e_tip_right: int


def _finalize_builder_solid(
    builder: _Builder,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    assembly_graph: BRepAssemblyGraph | None = None,
    curve_surface_tolerance: float = 0.0,
    curve_surface_scale: float = 1.0,
) -> BRepModel:
    geom0, patches, bounds, orientations, tags, trims = builder.geometry(
        solid=True, assembly_graph=assembly_graph
    )
    face_gaps = _certify_edge_face_gap_bounds(
        geom0,
        patches,
        parameter_bounds=bounds,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    if face_gaps is None:
        raise ValueError("Sheet-metal B-Rep coedge face gaps could not be certified.")
    vertex_gaps = _certify_edge_vertex_gap_bounds(
        np.asarray(geom0.vertex_points, dtype=np.float64),
        geom0.vertex_exact_points,
        geom0.vertex_roots,
        geom0.curves,
        geom0.edge_curves,
        np.asarray(geom0.edge_ranges, dtype=np.float64),
        geom0.edge_vertices,
        geom0.edge_endpoint_roots,
    )
    geom, patches, bounds, orientations, tags, trims = builder.geometry(
        solid=True,
        assembly_graph=assembly_graph,
        edge_vertex_gap_bounds=vertex_gaps,
        edge_face_gap_bounds=face_gaps
        if any(value > 0.0 for value in face_gaps)
        else None,
    )
    return assemble_brep_model(
        geom,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
        curve_surface_tolerance=curve_surface_tolerance,
        curve_surface_scale=curve_surface_scale,
    )


def _conic_generator_pcurve(
    root: ConicParameterRoot,
    edge_vertices: tuple[int, int],
    v0: int,
    v1: int,
    edge_range: tuple[float, float],
    angle_realization: float,
    /,
) -> tuple[ConicRootLinePCurve, int]:
    t0 = Fraction.from_float(edge_range[0])
    t1 = Fraction.from_float(edge_range[1])
    dt = t1 - t0
    if edge_vertices == (v0, v1):
        slope, origin, sense_fwd = _ONE_F / dt, -t0 / dt, 1
    elif edge_vertices == (v1, v0):
        slope, origin, sense_fwd = -_ONE_F / dt, t1 / dt, -1
    else:
        raise ValueError("Generator edge vertices do not match expected seam vertices.")
    return (
        ConicRootLinePCurve(
            root,
            origin,
            slope,
            angle_realization=angle_realization,
            parameter_range=(edge_range[0], edge_range[1]),
        ),
        sense_fwd,
    )


def _exact_root_point3(root: ConicParameterRoot, /) -> _Vec3F:
    raw = root.exact_point()
    if (
        not isinstance(raw[0], Fraction)
        or not isinstance(raw[1], Fraction)
        or not isinstance(raw[2], Fraction)
    ):
        raise RuntimeError("Rational conic root must produce Fraction coordinates.")
    return (raw[0], raw[1], raw[2])


def _make_cylinder_and_circles(
    center0: _Vec3F,
    center1: _Vec3F,
    e1: _Vec3F,
    e2: _Vec3F,
    axis_vec: _Vec3F,
    radius: Fraction,
    /,
) -> tuple[CylinderPatch, CircleCurve, CircleCurve]:
    cyl = CylinderPatch(
        _to_f3(center0),
        _to_f3(e1),
        _to_f3(e2),
        _to_f3(axis_vec),
        float(radius),
        origin_exact=center0,
        first_axis_exact=e1,
        second_axis_exact=e2,
        axis_exact=axis_vec,
        radius_exact=radius,
    )
    c0 = CircleCurve(
        _to_f3(center0),
        _to_f3(e1),
        _to_f3(e2),
        float(radius),
        center_exact=center0,
        first_axis_exact=e1,
        second_axis_exact=e2,
        radius_exact=radius,
    )
    c1 = CircleCurve(
        _to_f3(center1),
        _to_f3(e1),
        _to_f3(e2),
        float(radius),
        center_exact=center1,
        first_axis_exact=e1,
        second_axis_exact=e2,
        radius_exact=radius,
    )
    return cyl, c0, c1


def _add_bend_cylinder_face(
    builder: _Builder,
    cyl: CylinderPatch,
    *,
    roots: tuple[ConicParameterRoot, ConicParameterRoot],
    edges: tuple[int, int, int, int],
    start_verts: tuple[int, int],
    ang_val: float,
    orientation: int,
    tag: str,
) -> int:
    root0, root1 = roots
    e_arc0, e_end, e_arc1, e_start = edges
    v0, v1 = start_verts
    pc_start, sense_fwd = _conic_generator_pcurve(
        root0,
        builder.edge_vertices[e_start],
        v0,
        v1,
        builder.edge_ranges[e_start],
        0.0,
    )
    box = np.asarray(
        (
            (min(0.0, root0.parameter_lower), 0.0),
            (max(ang_val, root1.parameter_upper), 1.0),
        ),
        dtype=np.float64,
    )
    return builder.face(
        cyl,
        box,
        orientation,
        tag,
        [
            [
                builder.coedge(e_arc0, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(
                    e_end, 1, ConicRootLinePCurve(root1, 0, 1, angle_realization=ang_val)
                ),
                builder.coedge(e_arc1, -1, LineCurve((0.0, 1.0), (1.0, 0.0))),
                builder.coedge(e_start, -sense_fwd, pc_start),
            ]
        ],
    )


def _build_bend_cylinders(
    builder: _Builder,
    frame: _BendFrame,
    bend_angle: float,
    tag_prefix: str,
    /,
) -> _BendWireData:
    c_ex, s_ex = _rational_cos_sin(bend_angle)
    axis_vec = _sub3(frame.p_in1, frame.p_in0)
    width_ex = _dot3(axis_vec, frame.v_unit)
    e1 = _scale3(Fraction(-1), frame.n_bend_unit)
    e2 = frame.u_unit
    center0 = _add3(frame.p_in0, _scale3(frame.r_in_exact, frame.n_bend_unit))
    center1 = _add3(center0, axis_vec)

    cyl_in, circ_in_0, circ_in_1 = _make_cylinder_and_circles(
        center0, center1, e1, e2, axis_vec, frame.r_in_exact
    )
    cyl_out, circ_out_0, circ_out_1 = _make_cylinder_and_circles(
        center0, center1, e1, e2, axis_vec, frame.r_out_exact
    )

    root_in_0 = ConicParameterRoot(circ_in_0, _ONE_F, _ZERO_F, turns=0)
    root_in_1 = ConicParameterRoot(circ_in_0, c_ex, s_ex, turns=0)
    root_out_0 = ConicParameterRoot(circ_out_0, _ONE_F, _ZERO_F, turns=0)
    root_out_1 = ConicParameterRoot(circ_out_0, c_ex, s_ex, turns=0)
    ang_val = root_in_1.parameter

    p_in_end0 = _exact_root_point3(root_in_1)
    p_out_end0 = _exact_root_point3(root_out_1)
    p_in_end1 = _add3(p_in_end0, axis_vec)
    p_out_end1 = _add3(p_out_end0, axis_vec)

    v_in_end0 = builder.vertex(_to_f3(p_in_end0), exact_point=p_in_end0)
    v_in_end1 = builder.vertex(_to_f3(p_in_end1), exact_point=p_in_end1)
    v_out_end0 = builder.vertex(_to_f3(p_out_end0), exact_point=p_out_end0)
    v_out_end1 = builder.vertex(_to_f3(p_out_end1), exact_point=p_out_end1)

    e_in_arc0 = builder.edge(circ_in_0, 0.0, ang_val, frame.v_in0, v_in_end0)
    e_in_arc1 = builder.edge(circ_in_1, 0.0, ang_val, frame.v_in1, v_in_end1)
    e_out_arc0 = builder.edge(circ_out_0, 0.0, ang_val, frame.v_out0, v_out_end0)
    e_out_arc1 = builder.edge(circ_out_1, 0.0, ang_val, frame.v_out1, v_out_end1)
    e_in_end = builder.edge(_line3(p_in_end0, p_in_end1), 0.0, 1.0, v_in_end0, v_in_end1)
    e_out_end = builder.edge(
        _line3(p_out_end0, p_out_end1), 0.0, 1.0, v_out_end0, v_out_end1
    )

    inner_face = _add_bend_cylinder_face(
        builder,
        cyl_in,
        roots=(root_in_0, root_in_1),
        edges=(e_in_arc0, e_in_end, e_in_arc1, frame.e_in_start),
        start_verts=(frame.v_in0, frame.v_in1),
        ang_val=ang_val,
        orientation=1,
        tag=f"{tag_prefix}:bend:inner",
    )
    outer_face = _add_bend_cylinder_face(
        builder,
        cyl_out,
        roots=(root_out_0, root_out_1),
        edges=(e_out_arc0, e_out_end, e_out_arc1, frame.e_out_start),
        start_verts=(frame.v_out0, frame.v_out1),
        ang_val=ang_val,
        orientation=-1,
        tag=f"{tag_prefix}:bend:outer",
    )
    tang = _add3(_scale3(c_ex, frame.u_unit), _scale3(s_ex, frame.n_bend_unit))
    return _BendWireData(
        inner_face=inner_face,
        outer_face=outer_face,
        v_in_end0=v_in_end0,
        v_in_end1=v_in_end1,
        v_out_end0=v_out_end0,
        v_out_end1=v_out_end1,
        p_in_end0=p_in_end0,
        p_in_end1=p_in_end1,
        p_out_end0=p_out_end0,
        p_out_end1=p_out_end1,
        e_in_arc0=e_in_arc0,
        e_in_arc1=e_in_arc1,
        e_out_arc0=e_out_arc0,
        e_out_arc1=e_out_arc1,
        e_in_end=e_in_end,
        e_out_end=e_out_end,
        tang=tang,
        axis_vec=axis_vec,
        width_ex=width_ex,
        angle_realized=ang_val,
    )


def _build_flange_planes(
    builder: _Builder,
    frame: _BendFrame,
    bend: _BendWireData,
    flange_length_exact: Fraction,
    miter_angle: float,
    tag_prefix: str,
    /,
) -> _FlangeWireData:
    flange_vec = _scale3(flange_length_exact, bend.tang)
    if miter_angle > 0.0:
        miter_inset_ex = Fraction.from_float(
            float(flange_length_exact) * math.tan(miter_angle)
        )
        if 2 * miter_inset_ex >= bend.width_ex:
            raise ValueError(
                "Miter angle is too large for flange_length and bend width; "
                "tip width must remain positive."
            )
        inset_vec = _scale3(miter_inset_ex, frame.v_unit)
        inset_ratio = miter_inset_ex / bend.width_ex
    else:
        inset_vec = (_ZERO_F, _ZERO_F, _ZERO_F)
        inset_ratio = _ZERO_F

    p_in_tip0 = _add3(_add3(bend.p_in_end0, flange_vec), inset_vec)
    p_in_tip1 = _sub3(_add3(bend.p_in_end1, flange_vec), inset_vec)
    p_out_tip0 = _add3(_add3(bend.p_out_end0, flange_vec), inset_vec)
    p_out_tip1 = _sub3(_add3(bend.p_out_end1, flange_vec), inset_vec)

    v_in_tip0 = builder.vertex(_to_f3(p_in_tip0), exact_point=p_in_tip0)
    v_in_tip1 = builder.vertex(_to_f3(p_in_tip1), exact_point=p_in_tip1)
    v_out_tip0 = builder.vertex(_to_f3(p_out_tip0), exact_point=p_out_tip0)
    v_out_tip1 = builder.vertex(_to_f3(p_out_tip1), exact_point=p_out_tip1)

    e_in_side0 = builder.edge(
        _line3(bend.p_in_end0, p_in_tip0), 0.0, 1.0, bend.v_in_end0, v_in_tip0
    )
    e_in_side1 = builder.edge(
        _line3(bend.p_in_end1, p_in_tip1), 0.0, 1.0, bend.v_in_end1, v_in_tip1
    )
    e_out_side0 = builder.edge(
        _line3(bend.p_out_end0, p_out_tip0), 0.0, 1.0, bend.v_out_end0, v_out_tip0
    )
    e_out_side1 = builder.edge(
        _line3(bend.p_out_end1, p_out_tip1), 0.0, 1.0, bend.v_out_end1, v_out_tip1
    )
    e_in_tip = builder.edge(_line3(p_in_tip0, p_in_tip1), 0.0, 1.0, v_in_tip0, v_in_tip1)
    e_out_tip = builder.edge(
        _line3(p_out_tip0, p_out_tip1), 0.0, 1.0, v_out_tip0, v_out_tip1
    )
    e_tip_left = builder.edge(
        _line3(p_out_tip0, p_in_tip0), 0.0, 1.0, v_out_tip0, v_in_tip0
    )
    e_tip_right = builder.edge(
        _line3(p_out_tip1, p_in_tip1), 0.0, 1.0, v_out_tip1, v_in_tip1
    )

    uv00: _Vec2F = (_ZERO_F, _ZERO_F)
    uv10: _Vec2F = (_ONE_F, inset_ratio)
    uv11: _Vec2F = (_ONE_F, _ONE_F - inset_ratio)
    uv01: _Vec2F = (_ZERO_F, _ONE_F)
    unit_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)

    builder.face(
        PlanePatch(_to_f3(bend.p_in_end0), _to_f3(flange_vec), _to_f3(bend.axis_vec)),
        unit_box,
        1,
        f"{tag_prefix}:flange:inner",
        [
            [
                builder.coedge(e_in_side0, 1, _line2(uv00, uv10)),
                builder.coedge(e_in_tip, 1, _line2(uv10, uv11)),
                builder.coedge(e_in_side1, -1, _line2(uv01, uv11)),
                builder.coedge(bend.e_in_end, -1, _line2(uv00, uv01)),
            ]
        ],
    )
    builder.face(
        PlanePatch(_to_f3(bend.p_out_end0), _to_f3(flange_vec), _to_f3(bend.axis_vec)),
        unit_box,
        -1,
        f"{tag_prefix}:flange:outer",
        [
            [
                builder.coedge(e_out_side0, 1, _line2(uv00, uv10)),
                builder.coedge(e_out_tip, 1, _line2(uv10, uv11)),
                builder.coedge(e_out_side1, -1, _line2(uv01, uv11)),
                builder.coedge(bend.e_out_end, -1, _line2(uv00, uv01)),
            ]
        ],
    )
    builder.face(
        PlanePatch(
            _to_f3(p_out_tip0),
            _to_f3(_sub3(p_in_tip0, p_out_tip0)),
            _to_f3(_sub3(p_out_tip1, p_out_tip0)),
        ),
        unit_box,
        -1,
        f"{tag_prefix}:flange:tip",
        [
            [
                builder.coedge(e_tip_left, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(e_in_tip, 1, LineCurve((1.0, 0.0), (0.0, 1.0))),
                builder.coedge(e_tip_right, -1, LineCurve((0.0, 1.0), (1.0, 0.0))),
                builder.coedge(e_out_tip, -1, LineCurve((0.0, 0.0), (0.0, 1.0))),
            ]
        ],
    )
    return _FlangeWireData(
        p_in_tip0=p_in_tip0,
        p_out_tip0=p_out_tip0,
        p_in_tip1=p_in_tip1,
        p_out_tip1=p_out_tip1,
        e_in_side0=e_in_side0,
        e_in_side1=e_in_side1,
        e_out_side0=e_out_side0,
        e_out_side1=e_out_side1,
        e_tip_left=e_tip_left,
        e_tip_right=e_tip_right,
    )


def _seam_cap_pcurve(
    builder: _Builder,
    edge_id: int,
    v_in: int,
    v_out: int,
    p_in: _Vec3F,
    p_out: _Vec3F,
    u_unit: _Vec3F,
    n_bend_unit: _Vec3F,
    /,
) -> tuple[LineCurve, int]:
    ev0, ev1 = builder.edge_vertices[edge_id]
    r0, r1 = builder.edge_ranges[edge_id]
    if (ev0, ev1) == (v_in, v_out):
        return _plane_pcurve_for_edge(p_in, u_unit, n_bend_unit, p_in, p_out, r0, r1), 1
    if (ev0, ev1) == (v_out, v_in):
        return _plane_pcurve_for_edge(p_in, u_unit, n_bend_unit, p_out, p_in, r0, r1), -1
    raise ValueError("Seam edge endpoints do not match bend start vertices.")


def _cap_bounds_from_uv(uv_pts: list[_Pt2], /) -> np.ndarray:
    xs = [pt[0] for pt in uv_pts]
    ws = [pt[1] for pt in uv_pts]
    return np.asarray(
        ((min(xs) - 1.0e-3, min(ws) - 1.0e-3), (max(xs) + 1.0e-3, max(ws) + 1.0e-3)),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class _CapSharedData:
    cap_left: PlanePatch
    cap_right: PlanePatch
    arc2_in: CircleCurve
    arc2_out: CircleCurve
    pc_left: LineCurve
    sense_left: int
    pc_right: LineCurve
    sense_right: int
    uv_in_end: _Vec2F
    uv_out_end: _Vec2F
    base_uv: list[_Pt2]


def _add_unmitered_end_caps(
    builder: _Builder,
    frame: _BendFrame,
    bend: _BendWireData,
    flange: _FlangeWireData,
    shared: _CapSharedData,
    tag_prefix: str,
    /,
) -> None:
    uv_in_tip = _solve_plane_uv_exact(
        frame.p_in0, frame.u_unit, frame.n_bend_unit, flange.p_in_tip0
    )
    uv_out_tip = _solve_plane_uv_exact(
        frame.p_in0, frame.u_unit, frame.n_bend_unit, flange.p_out_tip0
    )
    cap_bounds = _cap_bounds_from_uv(
        [*shared.base_uv, _to_f2(uv_in_tip), _to_f2(uv_out_tip)]
    )
    for (
        patch,
        orient,
        suffix,
        e_out_arc,
        e_out_s,
        e_tip,
        e_in_s,
        e_in_arc,
        e_seam,
        sense,
        pc,
    ) in (
        (
            shared.cap_left,
            1,
            "left",
            bend.e_out_arc0,
            flange.e_out_side0,
            flange.e_tip_left,
            flange.e_in_side0,
            bend.e_in_arc0,
            frame.e_left_start,
            shared.sense_left,
            shared.pc_left,
        ),
        (
            shared.cap_right,
            -1,
            "right",
            bend.e_out_arc1,
            flange.e_out_side1,
            flange.e_tip_right,
            flange.e_in_side1,
            bend.e_in_arc1,
            frame.e_right_start,
            shared.sense_right,
            shared.pc_right,
        ),
    ):
        builder.face(
            patch,
            cap_bounds,
            orient,
            f"{tag_prefix}:cap:{suffix}",
            [
                [
                    builder.coedge(e_out_arc, 1, shared.arc2_out),
                    builder.coedge(e_out_s, 1, _line2(shared.uv_out_end, uv_out_tip)),
                    builder.coedge(e_tip, 1, _line2(uv_out_tip, uv_in_tip)),
                    builder.coedge(e_in_s, -1, _line2(shared.uv_in_end, uv_in_tip)),
                    builder.coedge(e_in_arc, -1, shared.arc2_in),
                    builder.coedge(e_seam, sense, pc),
                ]
            ],
        )


def _add_mitered_end_caps(
    builder: _Builder,
    frame: _BendFrame,
    bend: _BendWireData,
    flange: _FlangeWireData,
    shared: _CapSharedData,
    tag_prefix: str,
    /,
) -> None:
    e_rad_left = builder.edge(
        _line3(bend.p_out_end0, bend.p_in_end0), 0.0, 1.0, bend.v_out_end0, bend.v_in_end0
    )
    e_rad_right = builder.edge(
        _line3(bend.p_out_end1, bend.p_in_end1), 0.0, 1.0, bend.v_out_end1, bend.v_in_end1
    )
    cap_bounds = _cap_bounds_from_uv(shared.base_uv)
    rect_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    sides = (
        (
            shared.cap_left,
            1,
            "left",
            bend.e_out_arc0,
            e_rad_left,
            bend.e_in_arc0,
            frame.e_left_start,
            shared.sense_left,
            shared.pc_left,
            bend.p_out_end0,
            flange.p_out_tip0,
            bend.p_in_end0,
            flange.e_out_side0,
            flange.e_tip_left,
            flange.e_in_side0,
        ),
        (
            shared.cap_right,
            -1,
            "right",
            bend.e_out_arc1,
            e_rad_right,
            bend.e_in_arc1,
            frame.e_right_start,
            shared.sense_right,
            shared.pc_right,
            bend.p_out_end1,
            flange.p_out_tip1,
            bend.p_in_end1,
            flange.e_out_side1,
            flange.e_tip_right,
            flange.e_in_side1,
        ),
    )
    for (
        patch,
        orient,
        suffix,
        e_out_arc,
        e_rad,
        e_in_arc,
        e_seam,
        sense,
        pc,
        p_out_e,
        p_out_t,
        p_in_e,
        e_out_s,
        e_tip,
        e_in_s,
    ) in sides:
        builder.face(
            patch,
            cap_bounds,
            orient,
            f"{tag_prefix}:bend:cap_{suffix}",
            [
                [
                    builder.coedge(e_out_arc, 1, shared.arc2_out),
                    builder.coedge(e_rad, 1, _line2(shared.uv_out_end, shared.uv_in_end)),
                    builder.coedge(e_in_arc, -1, shared.arc2_in),
                    builder.coedge(e_seam, sense, pc),
                ]
            ],
        )
        builder.face(
            PlanePatch(
                _to_f3(p_out_e),
                _to_f3(_sub3(p_out_t, p_out_e)),
                _to_f3(_sub3(p_in_e, p_out_e)),
            ),
            rect_box,
            orient,
            f"{tag_prefix}:miter:{suffix}",
            [
                [
                    builder.coedge(e_out_s, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                    builder.coedge(e_tip, 1, LineCurve((1.0, 0.0), (0.0, 1.0))),
                    builder.coedge(e_in_s, -1, LineCurve((0.0, 1.0), (1.0, 0.0))),
                    builder.coedge(e_rad, -1, LineCurve((0.0, 0.0), (0.0, 1.0))),
                ]
            ],
        )


def _build_bend_end_caps(
    builder: _Builder,
    frame: _BendFrame,
    bend: _BendWireData,
    flange: _FlangeWireData,
    miter_angle: float,
    tag_prefix: str,
    /,
) -> None:
    cap_left = PlanePatch(
        _to_f3(frame.p_in0), _to_f3(frame.u_unit), _to_f3(frame.n_bend_unit)
    )
    cap_right = PlanePatch(
        _to_f3(frame.p_in1), _to_f3(frame.u_unit), _to_f3(frame.n_bend_unit)
    )
    c2_center: _Vec2F = (_ZERO_F, frame.r_in_exact)
    c2_e1: _Vec2F = (_ZERO_F, Fraction(-1))
    c2_e2: _Vec2F = (_ONE_F, _ZERO_F)
    arc2_in = CircleCurve(
        _to_f2(c2_center),
        _to_f2(c2_e1),
        _to_f2(c2_e2),
        float(frame.r_in_exact),
        center_exact=c2_center,
        first_axis_exact=c2_e1,
        second_axis_exact=c2_e2,
        radius_exact=frame.r_in_exact,
    )
    arc2_out = CircleCurve(
        _to_f2(c2_center),
        _to_f2(c2_e1),
        _to_f2(c2_e2),
        float(frame.r_out_exact),
        center_exact=c2_center,
        first_axis_exact=c2_e1,
        second_axis_exact=c2_e2,
        radius_exact=frame.r_out_exact,
    )
    pc_left, sense_left = _seam_cap_pcurve(
        builder,
        frame.e_left_start,
        frame.v_in0,
        frame.v_out0,
        frame.p_in0,
        frame.p_out0,
        frame.u_unit,
        frame.n_bend_unit,
    )
    pc_right, sense_right = _seam_cap_pcurve(
        builder,
        frame.e_right_start,
        frame.v_in1,
        frame.v_out1,
        frame.p_in1,
        frame.p_out1,
        frame.u_unit,
        frame.n_bend_unit,
    )
    uv_in_end = _solve_plane_uv_exact(
        frame.p_in0, frame.u_unit, frame.n_bend_unit, bend.p_in_end0
    )
    uv_out_end = _solve_plane_uv_exact(
        frame.p_in0, frame.u_unit, frame.n_bend_unit, bend.p_out_end0
    )
    base_uv: list[_Pt2] = [
        (0.0, float(-frame.r_out_exact + frame.r_in_exact)),
        (0.0, 0.0),
        _to_f2(uv_out_end),
        _to_f2(uv_in_end),
        (-float(frame.r_out_exact), float(frame.r_in_exact - frame.r_out_exact)),
        (float(frame.r_out_exact), float(frame.r_in_exact + frame.r_out_exact)),
    ]
    shared = _CapSharedData(
        cap_left=cap_left,
        cap_right=cap_right,
        arc2_in=arc2_in,
        arc2_out=arc2_out,
        pc_left=pc_left,
        sense_left=sense_left,
        pc_right=pc_right,
        sense_right=sense_right,
        uv_in_end=uv_in_end,
        uv_out_end=uv_out_end,
        base_uv=base_uv,
    )
    if miter_angle == 0.0:
        _add_unmitered_end_caps(builder, frame, bend, flange, shared, tag_prefix)
    else:
        _add_mitered_end_caps(builder, frame, bend, flange, shared, tag_prefix)


def _attach_bend_and_flange(
    builder: _Builder,
    frame: _BendFrame,
    *,
    flange_length_exact: Fraction,
    bend_angle: float,
    miter_angle: float,
    tag_prefix: str = "sheet:flange",
) -> tuple[int, int, float]:
    bend = _build_bend_cylinders(builder, frame, bend_angle, tag_prefix)
    flange = _build_flange_planes(
        builder, frame, bend, flange_length_exact, miter_angle, tag_prefix
    )
    _build_bend_end_caps(builder, frame, bend, flange, miter_angle, tag_prefix)
    return bend.inner_face, bend.outer_face, bend.angle_realized


def _bend_frame_for_direction(
    direction: SheetMetalBendDirection,
    *,
    verts: tuple[int, int, int, int],
    edges: tuple[int, int, int, int],
    points: tuple[_Vec3F, _Vec3F, _Vec3F, _Vec3F],
    axes: tuple[_Vec3F, _Vec3F, _Vec3F],
    radii: tuple[Fraction, Fraction],
) -> _BendFrame:
    v_b0, v_b1, v_o0, v_o1 = verts
    e_bend, e_opp, e_left, e_right = edges
    p_b0, p_b1, p_o0, p_o1 = points
    u_unit, v_unit, n_unit = axes
    r_in_exact, r_out_exact = radii
    match direction:
        case "up":
            return _BendFrame(
                v_in0=v_b0,
                v_in1=v_b1,
                v_out0=v_o0,
                v_out1=v_o1,
                e_in_start=e_bend,
                e_out_start=e_opp,
                e_left_start=e_left,
                e_right_start=e_right,
                p_in0=p_b0,
                p_in1=p_b1,
                p_out0=p_o0,
                p_out1=p_o1,
                u_unit=u_unit,
                v_unit=v_unit,
                n_bend_unit=n_unit,
                r_in_exact=r_in_exact,
                r_out_exact=r_out_exact,
            )
        case "down":
            return _BendFrame(
                v_in0=v_o1,
                v_in1=v_o0,
                v_out0=v_b1,
                v_out1=v_b0,
                e_in_start=e_opp,
                e_out_start=e_bend,
                e_left_start=e_right,
                e_right_start=e_left,
                p_in0=p_o1,
                p_in1=p_o0,
                p_out0=p_b1,
                p_out1=p_b0,
                u_unit=u_unit,
                v_unit=_scale3(Fraction(-1), v_unit),
                n_bend_unit=_scale3(Fraction(-1), n_unit),
                r_in_exact=r_in_exact,
                r_out_exact=r_out_exact,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _copy_preserved_model_into_builder(
    model: BRepModel,
    skip_faces: set[int],
    /,
) -> tuple[_Builder, dict[int, int], dict[int, int], dict[int, int]]:
    geometry = model.geometry
    builder = _Builder()
    used_edges: set[int] = set()
    used_vertices: set[int] = set()
    for face_idx in range(len(model.patches)):
        if face_idx in skip_faces:
            continue
        for loop in geometry.face_loops[face_idx]:
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                used_edges.add(edge)
                v0, v1 = geometry.edge_vertices[edge]
                used_vertices.add(v0)
                used_vertices.add(v1)

    vertex_map: dict[int, int] = {}
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    for old_v in sorted(used_vertices):
        vertex_map[old_v] = builder.vertex(
            pts[old_v],
            exact_point=geometry.vertex_exact_points[old_v],
            root=geometry.vertex_roots[old_v],
        )

    edge_map: dict[int, int] = {}
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    for old_e in sorted(used_edges):
        curve_idx = geometry.edge_curves[old_e]
        v0, v1 = geometry.edge_vertices[old_e]
        first, last = float(ranges[old_e, 0]), float(ranges[old_e, 1])
        if curve_idx < 0:
            edge_map[old_e] = builder.degenerate(
                vertex_map[v0],
                first,
                last,
                endpoint_roots=geometry.edge_endpoint_roots[old_e],
            )
        else:
            edge_map[old_e] = builder.edge(
                geometry.curves[curve_idx],
                first,
                last,
                vertex_map[v0],
                vertex_map[v1],
                endpoint_roots=geometry.edge_endpoint_roots[old_e],
            )

    face_map: dict[int, int] = {}
    bounds_arr = np.asarray(model.parameter_bounds, dtype=np.float64)
    for old_f in range(len(model.patches)):
        if old_f in skip_faces:
            continue
        new_loops = [
            [
                builder.coedge(
                    edge_map[geometry.coedge_edges[c]],
                    geometry.coedge_senses[c],
                    geometry.pcurves[c],
                    endpoint_roots=geometry.coedge_endpoint_roots[c],
                )
                for c in loop
            ]
            for loop in geometry.face_loops[old_f]
        ]
        face_map[old_f] = builder.face(
            model.patches[old_f],
            bounds_arr[old_f],
            _solid_face_sign(model, old_f),
            model.physical_tags[old_f],
            new_loops,
        )
    return builder, face_map, edge_map, vertex_map


# ---------------------------------------------------------------------------
# Rectangular Bend Relief Assembly


@dataclass(frozen=True, slots=True)
class _SideWallData:
    side_face: int
    edge_base: int
    edge_opp: int
    far_b: int
    far_o: int
    p_b_far: _Vec3F
    p_o_far: _Vec3F


def _find_adjacent_side_wall(
    model: BRepModel,
    wall: _BoundaryWallInfo,
    corner_b: int,
    corner_o: int,
    seam_edge: int,
    relief_depth: float,
    /,
) -> _SideWallData:
    geometry = model.geometry
    incident = _edge_incident_faces(model, seam_edge)
    if len(incident) != 2 or wall.wall_face not in incident:
        raise ValueError("Rectangular relief requires a manifold corner edge.")
    side_face = incident[1] if incident[0] == wall.wall_face else incident[0]
    if not isinstance(model.patches[side_face], PlanePatch):
        raise ValueError(
            "Rectangular relief requires planar side walls adjacent to bend_edge."
        )
    if (
        len(geometry.face_loops[side_face]) != 1
        or len(geometry.face_loops[side_face][0]) != 4
    ):
        raise ValueError(
            "Rectangular relief requires four-edge side walls adjacent to bend_edge."
        )
    n_side = _plane_outward_normal(model, side_face)
    if (
        abs(float(np.dot(n_side, _to_np3(wall.n_unit)))) > _NORMAL_TOL
        or abs(float(np.dot(n_side, _to_np3(wall.u_unit)))) > _NORMAL_TOL
    ):
        raise ValueError(
            "Side wall for rectangular relief must be perpendicular to base_face and bend_edge."
        )
    side_edges = tuple(
        geometry.coedge_edges[c] for c in geometry.face_loops[side_face][0]
    )
    e_base_list = [
        e
        for e in side_edges
        if e != seam_edge and e in set(model.topology.face_edges[wall.base_face])
    ]
    e_opp_list = [
        e
        for e in side_edges
        if e != seam_edge and e in set(model.topology.face_edges[wall.opp_face])
    ]
    if len(e_base_list) != 1 or len(e_opp_list) != 1:
        raise ValueError(
            "Side wall must share one edge with base_face and one with opposite face."
        )
    e_base, e_opp = e_base_list[0], e_opp_list[0]
    eb_v0, eb_v1 = geometry.edge_vertices[e_base]
    eo_v0, eo_v1 = geometry.edge_vertices[e_opp]
    far_b = eb_v1 if eb_v0 == corner_b else eb_v0
    far_o = eo_v1 if eo_v0 == corner_o else eo_v0
    p_b_far = _vertex_exact(model, far_b)
    p_o_far = _vertex_exact(model, far_o)
    edge_len = float(
        np.linalg.norm(_to_np3(_sub3(p_b_far, _vertex_exact(model, corner_b))))
    )
    if edge_len <= relief_depth + _LENGTH_TOL:
        raise ValueError(
            f"Rectangular relief_depth ({relief_depth}) must be strictly smaller than "
            f"adjacent edge length ({edge_len})."
        )
    return _SideWallData(side_face, e_base, e_opp, far_b, far_o, p_b_far, p_o_far)


def _directed_plane_coedge(
    builder: _Builder,
    p_origin: _Vec3F,
    p_first: _Vec3F,
    p_second: _Vec3F,
    edge_id: int,
    start_v: int,
    end_v: int,
    /,
) -> int:
    ev0, ev1 = builder.edge_vertices[edge_id]
    r0, r1 = builder.edge_ranges[edge_id]
    ex0 = builder.vertex_exact_points[ev0]
    ex1 = builder.vertex_exact_points[ev1]
    pt0 = (
        _exact3_from_array(np.asarray(builder.vertices[ev0], dtype=np.float64))
        if ex0 is None
        else ex0
    )
    pt1 = (
        _exact3_from_array(np.asarray(builder.vertices[ev1], dtype=np.float64))
        if ex1 is None
        else ex1
    )
    pc = _plane_pcurve_for_edge(p_origin, p_first, p_second, pt0, pt1, r0, r1)
    if (ev0, ev1) == (start_v, end_v):
        return builder.coedge(edge_id, 1, pc)
    if (ev0, ev1) == (end_v, start_v):
        return builder.coedge(edge_id, -1, pc)
    raise ValueError("Notched face edge endpoints disagree with expected direction.")


@dataclass(frozen=True, slots=True)
class _NotchReplacement:
    old_bend_edge: int
    old_side0_edge: int
    old_side1_edge: int
    new_side0_edge: int
    new_side1_edge: int
    notch_edges: tuple[int, int, int, int, int]
    notch_verts: tuple[int, int, int, int, int, int]


def _rebuild_notched_skin_face(
    builder: _Builder,
    model: BRepModel,
    skin_face: int,
    spec: _NotchReplacement,
    edge_map: dict[int, int],
    vertex_map: dict[int, int],
    /,
) -> int:
    geometry = model.geometry
    patch = model.patches[skin_face]
    if not isinstance(patch, PlanePatch):
        raise TypeError("Notched skin face must be a PlanePatch.")
    p_origin = _exact3_from_array(np.asarray(patch.origin, dtype=np.float64))
    p_first = _exact3_from_array(np.asarray(patch.first_axis, dtype=np.float64))
    p_second = _exact3_from_array(np.asarray(patch.second_axis, dtype=np.float64))
    v_cut0 = spec.notch_verts[0]
    v_cut1 = spec.notch_verts[5]

    def add_co(eid: int, sv: int, ev: int) -> int:
        return _directed_plane_coedge(builder, p_origin, p_first, p_second, eid, sv, ev)

    def shortened_coedge(new_edge: int, cut_v: int, dir_start: int) -> int:
        sv0, sv1 = builder.edge_vertices[new_edge]
        far_v = sv0 if sv1 == cut_v else sv1
        if dir_start in vertex_map and vertex_map[dir_start] == far_v:
            return add_co(new_edge, far_v, cut_v)
        return add_co(new_edge, cut_v, far_v)

    rebuilt_outer: list[int] = []
    for coedge in geometry.face_loops[skin_face][0]:
        old_e = geometry.coedge_edges[coedge]
        old_sense = geometry.coedge_senses[coedge]
        ov0, ov1 = geometry.edge_vertices[old_e]
        dir_start = ov0 if old_sense > 0 else ov1
        if old_e == spec.old_bend_edge:
            forward = dir_start in geometry.edge_vertices[spec.old_side0_edge]
            seq_e = spec.notch_edges if forward else tuple(reversed(spec.notch_edges))
            seq_v = spec.notch_verts if forward else tuple(reversed(spec.notch_verts))
            for idx, ne in enumerate(seq_e):
                rebuilt_outer.append(add_co(ne, seq_v[idx], seq_v[idx + 1]))
        elif old_e == spec.old_side0_edge:
            rebuilt_outer.append(shortened_coedge(spec.new_side0_edge, v_cut0, dir_start))
        elif old_e == spec.old_side1_edge:
            rebuilt_outer.append(shortened_coedge(spec.new_side1_edge, v_cut1, dir_start))
        else:
            rebuilt_outer.append(
                builder.coedge(
                    edge_map[old_e],
                    old_sense,
                    geometry.pcurves[coedge],
                    endpoint_roots=geometry.coedge_endpoint_roots[coedge],
                )
            )
    other_loops = [
        [
            builder.coedge(
                edge_map[geometry.coedge_edges[c]],
                geometry.coedge_senses[c],
                geometry.pcurves[c],
                endpoint_roots=geometry.coedge_endpoint_roots[c],
            )
            for c in loop
        ]
        for loop in geometry.face_loops[skin_face][1:]
    ]
    return builder.face(
        patch,
        np.asarray(model.parameter_bounds[skin_face], dtype=np.float64),
        _solid_face_sign(model, skin_face),
        model.physical_tags[skin_face],
        [rebuilt_outer, *other_loops],
    )


def _rect_wall_coedge(
    builder: _Builder,
    edge_id: int,
    target_start: int,
    target_end: int,
    uv_a: _Vec2F,
    uv_b: _Vec2F,
    /,
) -> int:
    ev0, ev1 = builder.edge_vertices[edge_id]
    r0, r1 = builder.edge_ranges[edge_id]
    t0, t1 = Fraction.from_float(r0), Fraction.from_float(r1)
    dt = t1 - t0
    if (ev0, ev1) == (target_start, target_end):
        start_uv, end_uv, sense = uv_a, uv_b, 1
    elif (ev0, ev1) == (target_end, target_start):
        start_uv, end_uv, sense = uv_b, uv_a, -1
    else:
        raise ValueError(f"Wall edge {edge_id} does not connect expected vertices.")
    du, dv = (end_uv[0] - start_uv[0]) / dt, (end_uv[1] - start_uv[1]) / dt
    orig = (start_uv[0] - t0 * du, start_uv[1] - t0 * dv)
    pc = LineCurve(
        _to_f2(orig), _to_f2((du, dv)), origin_exact=orig, direction_exact=(du, dv)
    )
    return builder.coedge(edge_id, sense, pc)


def _add_rect_wall(
    builder: _Builder,
    *,
    verts: tuple[int, int, int, int],
    points: tuple[_Vec3F, _Vec3F, _Vec3F],
    edges: tuple[int, int, int, int],
    outward_hint: _Vec3F,
    tag: str,
) -> int:
    """Add a 4-edge planar wall. ``verts=(v_b0,v_b1,v_o0,v_o1)``, ``edges=(base,opp,left,right)``."""
    v_b0, v_b1, v_o0, v_o1 = verts
    p_b0, p_o0, p_o1 = points
    e_base, e_opp, e_left, e_right = edges
    e1 = _sub3(p_o1, p_o0)
    e2 = _sub3(p_b0, p_o0)
    orient = 1 if _dot3(_cross3(e1, e2), outward_hint) > 0 else -1
    uv00: _Vec2F = (_ZERO_F, _ZERO_F)
    uv10: _Vec2F = (_ONE_F, _ZERO_F)
    uv11: _Vec2F = (_ONE_F, _ONE_F)
    uv01: _Vec2F = (_ZERO_F, _ONE_F)
    return builder.face(
        PlanePatch(_to_f3(p_o0), _to_f3(e1), _to_f3(e2)),
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
        orient,
        tag,
        [
            [
                _rect_wall_coedge(builder, e_opp, v_o0, v_o1, uv00, uv10),
                _rect_wall_coedge(builder, e_right, v_o1, v_b1, uv10, uv11),
                _rect_wall_coedge(builder, e_base, v_b1, v_b0, uv11, uv01),
                _rect_wall_coedge(builder, e_left, v_b0, v_o0, uv01, uv00),
            ]
        ],
    )


def _notch_points_and_verts(
    builder: _Builder,
    p0: _Vec3F,
    p1: _Vec3F,
    u_back: _Vec3F,
    v_in: _Vec3F,
    /,
) -> tuple[
    tuple[_Vec3F, ...],
    tuple[int, int, int, int, int, int],
    tuple[int, int, int, int, int],
]:
    p_cut0 = _add3(p0, u_back)
    p_in0 = _add3(p_cut0, v_in)
    p_tab0 = _add3(p0, v_in)
    p_tab1 = _sub3(p1, v_in)
    p_cut1 = _add3(p1, u_back)
    p_in1 = _sub3(p_cut1, v_in)
    pts = (p_cut0, p_in0, p_tab0, p_tab1, p_in1, p_cut1)
    vs = tuple(builder.vertex(_to_f3(p), exact_point=p) for p in pts)
    es = tuple(
        builder.edge(_line3(pts[i], pts[i + 1]), 0.0, 1.0, vs[i], vs[i + 1])
        for i in range(5)
    )
    return (
        pts,
        (vs[0], vs[1], vs[2], vs[3], vs[4], vs[5]),
        (es[0], es[1], es[2], es[3], es[4]),
    )


def _assemble_rectangular_relief_flange(
    model: BRepModel,
    wall: _BoundaryWallInfo,
    spec: SheetMetalBendSpec,
    bend_direction: SheetMetalBendDirection,
    /,
) -> tuple[
    _Builder,
    dict[int, int],
    dict[int, int],
    dict[int, int],
    int,
    int,
    _Vec3F,
    _Vec3F,
    float,
]:
    w_r = Fraction.from_float(spec.relief_width)
    d_r = Fraction.from_float(spec.relief_depth)
    if 2 * w_r >= wall.width_exact:
        raise ValueError(
            "Rectangular relief_width must be strictly less than half the bend edge width."
        )
    s0 = _find_adjacent_side_wall(
        model, wall, wall.v_b0, wall.v_o0, wall.edge_left, spec.relief_depth
    )
    s1 = _find_adjacent_side_wall(
        model, wall, wall.v_b1, wall.v_o1, wall.edge_right, spec.relief_depth
    )
    skip = {wall.wall_face, wall.base_face, wall.opp_face, s0.side_face, s1.side_face}
    builder, face_map, edge_map, vertex_map = _copy_preserved_model_into_builder(
        model, skip
    )

    u_back = _scale3(-d_r, wall.u_unit)
    v_in = _scale3(w_r, wall.v_unit)
    pb, vb, eb = _notch_points_and_verts(builder, wall.p_b0, wall.p_b1, u_back, v_in)
    po, vo, eo = _notch_points_and_verts(builder, wall.p_o0, wall.p_o1, u_back, v_in)
    ev = tuple(
        builder.edge(_line3(po[i], pb[i]), 0.0, 1.0, vo[i], vb[i]) for i in range(6)
    )

    def far_vert_edge(side: _SideWallData, seam: int) -> int:
        cands = [
            model.geometry.coedge_edges[c]
            for c in model.geometry.face_loops[side.side_face][0]
            if model.geometry.coedge_edges[c] not in (seam, side.edge_base, side.edge_opp)
        ]
        if len(cands) != 1:
            raise ValueError("Side wall lacks a unique far thickness edge.")
        return edge_map[cands[0]]

    e_s0_eb = builder.edge(
        _line3(s0.p_b_far, pb[0]), 0.0, 1.0, vertex_map[s0.far_b], vb[0]
    )
    e_s0_eo = builder.edge(
        _line3(s0.p_o_far, po[0]), 0.0, 1.0, vertex_map[s0.far_o], vo[0]
    )
    e_s1_eb = builder.edge(
        _line3(s1.p_b_far, pb[5]), 0.0, 1.0, vertex_map[s1.far_b], vb[5]
    )
    e_s1_eo = builder.edge(
        _line3(s1.p_o_far, po[5]), 0.0, 1.0, vertex_map[s1.far_o], vo[5]
    )

    face_map[wall.base_face] = _rebuild_notched_skin_face(
        builder,
        model,
        wall.base_face,
        _NotchReplacement(
            wall.edge_bend, s0.edge_base, s1.edge_base, e_s0_eb, e_s1_eb, eb, vb
        ),
        edge_map,
        vertex_map,
    )
    face_map[wall.opp_face] = _rebuild_notched_skin_face(
        builder,
        model,
        wall.opp_face,
        _NotchReplacement(
            wall.edge_opp, s0.edge_opp, s1.edge_opp, e_s0_eo, e_s1_eo, eo, vo
        ),
        edge_map,
        vertex_map,
    )
    neg_v = _scale3(Fraction(-1), wall.v_unit)
    face_map[s0.side_face] = _add_rect_wall(
        builder,
        verts=(vertex_map[s0.far_b], vb[0], vertex_map[s0.far_o], vo[0]),
        points=(s0.p_b_far, s0.p_o_far, po[0]),
        edges=(e_s0_eb, e_s0_eo, far_vert_edge(s0, wall.edge_left), ev[0]),
        outward_hint=neg_v,
        tag=model.physical_tags[s0.side_face],
    )
    face_map[s1.side_face] = _add_rect_wall(
        builder,
        verts=(vb[5], vertex_map[s1.far_b], vo[5], vertex_map[s1.far_o]),
        points=(pb[5], po[5], s1.p_o_far),
        edges=(e_s1_eb, e_s1_eo, ev[5], far_vert_edge(s1, wall.edge_right)),
        outward_hint=wall.v_unit,
        tag=model.physical_tags[s1.side_face],
    )
    for idx, hint, tag in (
        (0, wall.u_unit, "sheet:relief:back_left"),
        (1, neg_v, "sheet:relief:side_left"),
        (3, wall.v_unit, "sheet:relief:side_right"),
        (4, wall.u_unit, "sheet:relief:back_right"),
    ):
        _add_rect_wall(
            builder,
            verts=(vb[idx], vb[idx + 1], vo[idx], vo[idx + 1]),
            points=(pb[idx], po[idx], po[idx + 1]),
            edges=(eb[idx], eo[idx], ev[idx], ev[idx + 1]),
            outward_hint=hint,
            tag=tag,
        )

    frame = _bend_frame_for_direction(
        bend_direction,
        verts=(vb[2], vb[3], vo[2], vo[3]),
        edges=(eb[2], eo[2], ev[2], ev[3]),
        points=(pb[2], pb[3], po[2], po[3]),
        axes=(wall.u_unit, wall.v_unit, wall.n_unit),
        radii=(spec.inner_radius_exact, spec.inner_radius_exact + wall.thickness_exact),
    )
    inner_f, outer_f, realized_angle = _attach_bend_and_flange(
        builder,
        frame,
        flange_length_exact=spec.flange_length_exact,
        bend_angle=spec.bend_angle,
        miter_angle=0.0,
    )
    return (
        builder,
        face_map,
        edge_map,
        vertex_map,
        inner_f,
        outer_f,
        pb[2],
        pb[3],
        realized_angle,
    )


def _face_aabb_3d(model: BRepModel, face_index: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Compute conservative 3D axis-aligned bounding box of a sheet-metal face."""
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    lo = np.full((3,), np.inf, dtype=np.float64)
    hi = np.full((3,), -np.inf, dtype=np.float64)
    for loop in geometry.face_loops[face_index]:
        for ce in loop:
            edge = geometry.coedge_edges[ce]
            v0, v1 = geometry.edge_vertices[edge]
            lo = np.minimum(lo, np.minimum(pts[v0], pts[v1]))
            hi = np.maximum(hi, np.maximum(pts[v0], pts[v1]))
            c_idx = geometry.edge_curves[edge]
            if c_idx >= 0 and isinstance(curve := geometry.curves[c_idx], CircleCurve):
                t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
                box_c = np.asarray(curve.bounding_box(t0, t1), dtype=np.float64)
                lo = np.minimum(lo, box_c[0])
                hi = np.maximum(hi, box_c[1])
    return lo, hi


def _plane_face_sampled_loop_2d(
    model: BRepModel,
    face_index: int,
    origin: np.ndarray,
    x_unit: np.ndarray,
    y_unit: np.ndarray,
    loop_index: int = 0,
    /,
) -> np.ndarray:
    """Project a planar face loop (lines + circular arcs) into a dense 2D polygon."""
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    out: list[tuple[float, float]] = []
    for ce in geometry.face_loops[face_index][loop_index]:
        edge = geometry.coedge_edges[ce]
        sense = geometry.coedge_senses[ce]
        c_idx = geometry.edge_curves[edge]
        if c_idx < 0:
            continue
        curve = geometry.curves[c_idx]
        if isinstance(curve, CircleCurve):
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            ts = np.linspace(t0, t1, 17, dtype=np.float64)
            if sense < 0:
                ts = ts[::-1]
            for t_val in ts[:-1]:
                p3 = np.asarray(
                    curve.evaluate(jnp.asarray(float(t_val), dtype=jnp.float64)),
                    dtype=np.float64,
                )
                rel = p3 - origin
                out.append((float(np.dot(rel, x_unit)), float(np.dot(rel, y_unit))))
        else:
            v0, v1 = geometry.edge_vertices[edge]
            v_start = v0 if sense > 0 else v1
            rel = pts[v_start] - origin
            out.append((float(np.dot(rel, x_unit)), float(np.dot(rel, y_unit))))
    return np.asarray(out, dtype=np.float64)


def _point_strictly_inside_plane_face(
    model: BRepModel,
    face_index: int,
    point_3d: np.ndarray,
    origin: np.ndarray,
    x_unit: np.ndarray,
    y_unit: np.ndarray,
    tol: float,
    /,
) -> bool:
    """Return True iff ``point_3d`` (on the plane of ``face_index``) lies strictly inside the face."""
    rel = point_3d - origin
    pt2 = (float(np.dot(rel, x_unit)), float(np.dot(rel, y_unit)))
    loops = model.geometry.face_loops[face_index]
    outer = _plane_face_sampled_loop_2d(model, face_index, origin, x_unit, y_unit, 0)
    if outer.shape[0] < 3:
        return False
    outer_pts = [(float(r[0]), float(r[1])) for r in outer]
    if not _point_strictly_in_polygon_2d(pt2, outer_pts, tol):
        return False
    for loop_idx in range(1, len(loops)):
        hole = _plane_face_sampled_loop_2d(
            model, face_index, origin, x_unit, y_unit, loop_idx
        )
        if hole.shape[0] >= 3 and _point_in_polygon_2d(
            np.asarray(pt2, dtype=np.float64), hole
        ):
            return False
    return True


def _check_plane_face_loops_valid_2d(model: BRepModel, face_index: int, /) -> None:
    """Verify a planar face's outer and inner loops are simple, valid, and mutually disjoint."""
    origin, x_unit, y_unit, _ = _plane_canonical_frame(model, face_index)
    n_loops = len(model.geometry.face_loops[face_index])
    outer = _plane_face_sampled_loop_2d(model, face_index, origin, x_unit, y_unit, 0)
    if outer.shape[0] < 3:
        raise ValueError(f"Modified planar face {face_index} collapsed.")
    outer_pts = [(float(r[0]), float(r[1])) for r in outer]
    char_len = max(
        1.0e-12,
        float(np.max(np.max(outer, axis=0) - np.min(outer, axis=0))),
    )
    tol = 1.0e-9 * char_len
    if abs(_polygon_signed_area_2d(outer)) <= tol * tol:
        raise ValueError(f"Modified planar face {face_index} has zero area.")
    if not _loop_is_simple_2d(outer_pts, tol):
        raise ValueError(
            f"Sheet-metal flange self-intersects: modified face {face_index} outer loop crosses itself."
        )
    outer_ccw = _ensure_ccw_2d(outer_pts)
    holes: list[list[_Pt2]] = []
    for l_idx in range(1, n_loops):
        hole = _plane_face_sampled_loop_2d(
            model, face_index, origin, x_unit, y_unit, l_idx
        )
        if hole.shape[0] < 3:
            continue
        hole_pts = _ensure_ccw_2d([(float(r[0]), float(r[1])) for r in hole])
        if not _loop_is_simple_2d(hole_pts, tol):
            raise ValueError(
                f"Sheet-metal flange self-intersects: inner loop on face {face_index} is invalid."
            )
        # Every hole vertex must lie strictly inside outer boundary and no edge may cross outer.
        for pt in hole_pts:
            if not _point_strictly_in_polygon_2d(pt, outer_ccw, tol):
                raise ValueError(
                    f"Sheet-metal flange relief collides with an existing hole on face {face_index}."
                )
        n_o, n_h = len(outer_ccw), len(hole_pts)
        for i in range(n_o):
            a0, a1 = outer_ccw[i], outer_ccw[(i + 1) % n_o]
            for j in range(n_h):
                b0, b1 = hole_pts[j], hole_pts[(j + 1) % n_h]
                if _segments_proper_cross_2d(a0, a1, b0, b1, tol):
                    raise ValueError(
                        f"Sheet-metal flange relief cuts across an existing hole on face {face_index}."
                    )
        for prev_h in holes:
            if _polygons_overlap_2d(prev_h, hole_pts, tol):
                raise ValueError(
                    f"Sheet-metal flange caused colliding inner loops on face {face_index}."
                )
        holes.append(hole_pts)


def _check_plane_plane_collision_3d(
    model: BRepModel,
    fa: int,
    fb: int,
    shared_e: set[int],
    shared_v: set[int],
    tol: float,
    /,
) -> None:
    """Detect 3D self-intersection between two planar faces."""
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    oa, xa, ya, na = _plane_canonical_frame(model, fa)
    ob, xb, yb, nb = _plane_canonical_frame(model, fb)
    da_plane = float(np.dot(na, oa))
    db_plane = float(np.dot(nb, ob))

    cross_ab = np.cross(na, nb)
    cross_norm = float(np.linalg.norm(cross_ab))
    if cross_norm <= 1.0e-8:
        # Parallel planes: check coplanar interior overlap.
        # Two adjacent faces sharing a boundary seam edge with opposite outward normals
        # (e.g. a bend end cap kissing a re-entrant L-corner wall from the opposite side)
        # have disjoint 3D material interiors and are not a 3D interpenetration.
        if abs(float(np.dot(na, ob)) - da_plane) > tol * 10.0:
            return
        if shared_e and float(np.dot(na, nb)) < 0.0:
            return
        pa = _ensure_ccw_2d(
            [
                (float(r[0]), float(r[1]))
                for r in _plane_face_sampled_loop_2d(model, fa, oa, xa, ya, 0)
            ]
        )
        pb = _ensure_ccw_2d(
            [
                (float(r[0]), float(r[1]))
                for r in _plane_face_sampled_loop_2d(model, fb, oa, xa, ya, 0)
            ]
        )
        if len(pa) >= 3 and len(pb) >= 3 and _polygons_overlap_2d(pa, pb, tol):
            raise ValueError(
                f"Sheet-metal flange self-intersects: coplanar faces ({fa}, {fb}) overlap in 3D."
            )
        return

    line_dir = cross_ab / cross_norm
    line_hits: list[np.ndarray] = []

    def check_edges_against_plane(
        src_f: int,
        dst_f: int,
        dst_o: np.ndarray,
        dst_x: np.ndarray,
        dst_y: np.ndarray,
        dst_n: np.ndarray,
        dst_d: float,
    ) -> None:
        for loop in geometry.face_loops[src_f]:
            for ce in loop:
                edge = geometry.coedge_edges[ce]
                if edge in shared_e:
                    v0, v1 = geometry.edge_vertices[edge]
                    line_hits.extend((pts[v0], pts[v1]))
                    continue
                c_idx = geometry.edge_curves[edge]
                if c_idx < 0:
                    continue
                curve = geometry.curves[c_idx]
                if isinstance(curve, CircleCurve):
                    t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
                    c3 = np.asarray(curve.center, dtype=np.float64)
                    e1 = np.asarray(curve.first_axis, dtype=np.float64)
                    e2 = np.asarray(curve.second_axis, dtype=np.float64)
                    r = float(np.asarray(curve.radius, dtype=np.float64))
                    # Solve r*(a_c cos t + b_c sin t) = rhs for t in (t0, t1).
                    a_c = r * float(np.dot(dst_n, e1))
                    b_c = r * float(np.dot(dst_n, e2))
                    rhs = dst_d - float(np.dot(dst_n, c3))
                    amp = math.hypot(a_c, b_c)
                    if amp > 1.0e-12 and abs(rhs) <= amp + tol:
                        ratio = float(np.clip(rhs / amp, -1.0, 1.0))
                        phi = math.atan2(b_c, a_c)
                        delta = math.acos(ratio)
                        for cand in (phi + delta, phi - delta):
                            # Shift into [t0, t1].
                            k_shift = math.floor((t0 - cand) / (2.0 * math.pi))
                            for k in (k_shift, k_shift + 1, k_shift + 2):
                                t_hit = cand + k * 2.0 * math.pi
                                if t0 + 1.0e-9 < t_hit < t1 - 1.0e-9:
                                    p_hit = c3 + r * (
                                        math.cos(t_hit) * e1 + math.sin(t_hit) * e2
                                    )
                                    if _point_strictly_inside_plane_face(
                                        model, dst_f, p_hit, dst_o, dst_x, dst_y, tol
                                    ):
                                        raise ValueError(
                                            f"Sheet-metal flange self-intersects in 3D: "
                                            f"arc on face {src_f} pierces face {dst_f}."
                                        )
                                    line_hits.append(p_hit)
                    continue
                v0, v1 = geometry.edge_vertices[edge]
                p0, p1 = pts[v0], pts[v1]
                d0 = float(np.dot(dst_n, p0)) - dst_d
                d1 = float(np.dot(dst_n, p1)) - dst_d
                if d0 * d1 < -tol * tol:
                    t = d0 / (d0 - d1)
                    hit = p0 + t * (p1 - p0)
                    if _point_strictly_inside_plane_face(
                        model, dst_f, hit, dst_o, dst_x, dst_y, tol
                    ):
                        raise ValueError(
                            f"Sheet-metal flange self-intersects in 3D: "
                            f"edge {edge} on face {src_f} pierces face {dst_f}."
                        )
                    line_hits.append(hit)
                elif abs(d0) <= tol and abs(d1) <= tol:
                    mid = 0.5 * (p0 + p1)
                    if _point_strictly_inside_plane_face(
                        model, dst_f, mid, dst_o, dst_x, dst_y, tol
                    ):
                        raise ValueError(
                            f"Sheet-metal flange self-intersects in 3D: "
                            f"edge {edge} on face {src_f} cuts across face {dst_f}."
                        )
                    line_hits.extend((p0, p1))
                else:
                    if abs(d0) <= tol and v0 not in shared_v:
                        if _point_strictly_inside_plane_face(
                            model, dst_f, p0, dst_o, dst_x, dst_y, tol
                        ):
                            raise ValueError(
                                f"Sheet-metal flange self-intersects in 3D: "
                                f"vertex {v0} on face {src_f} penetrates face {dst_f}."
                            )
                        line_hits.append(p0)
                    if abs(d1) <= tol and v1 not in shared_v:
                        if _point_strictly_inside_plane_face(
                            model, dst_f, p1, dst_o, dst_x, dst_y, tol
                        ):
                            raise ValueError(
                                f"Sheet-metal flange self-intersects in 3D: "
                                f"vertex {v1} on face {src_f} penetrates face {dst_f}."
                            )
                        line_hits.append(p1)

    check_edges_against_plane(fa, fb, ob, xb, yb, nb, db_plane)
    check_edges_against_plane(fb, fa, oa, xa, ya, na, da_plane)

    if len(line_hits) >= 2:
        line_hits.sort(key=lambda pt: float(np.dot(pt - oa, line_dir)))
        for p0, p1 in zip(line_hits, line_hits[1:], strict=False):
            if float(np.linalg.norm(p1 - p0)) <= tol * 10.0:
                continue
            mid = 0.5 * (p0 + p1)
            if _point_strictly_inside_plane_face(
                model, fa, mid, oa, xa, ya, tol
            ) and _point_strictly_inside_plane_face(model, fb, mid, ob, xb, yb, tol):
                raise ValueError(
                    f"Sheet-metal flange self-intersects in 3D: faces ({fa}, {fb}) cross."
                )


def _check_cylinder_plane_collision_3d(
    model: BRepModel,
    cyl_f: int,
    plane_f: int,
    shared_e: set[int],
    tol: float,
    /,
) -> None:
    """Detect 3D self-intersection between a cylindrical bend face and a planar face."""
    if shared_e:
        # A plane sharing an edge with a bend cylinder is either a tangent skin or
        # a perpendicular end cap; both lie on one side of the cylinder.
        return
    cyl = model.patches[cyl_f]
    if not isinstance(cyl, CylinderPatch):
        return
    u0, u1, v0, v1 = _cylinder_uv_bounds(model, cyl_f)
    orig = np.asarray(cyl.origin, dtype=np.float64)
    e1 = np.asarray(cyl.first_axis, dtype=np.float64)
    e2 = np.asarray(cyl.second_axis, dtype=np.float64)
    axis = np.asarray(cyl.axis, dtype=np.float64)
    r = float(np.asarray(cyl.radius, dtype=np.float64))
    op, xp, yp, np_vec = _plane_canonical_frame(model, plane_f)
    dp = float(np.dot(np_vec, op))

    # Test generators along the cylinder arc against plane_f.
    for u_val in np.linspace(u0, u1, 17, dtype=np.float64):
        rad = r * (math.cos(float(u_val)) * e1 + math.sin(float(u_val)) * e2)
        p0 = orig + v0 * axis + rad
        p1 = orig + v1 * axis + rad
        d0 = float(np.dot(np_vec, p0)) - dp
        d1 = float(np.dot(np_vec, p1)) - dp
        if d0 * d1 < -tol * tol:
            hit = p0 + (d0 / (d0 - d1)) * (p1 - p0)
            if _point_strictly_inside_plane_face(model, plane_f, hit, op, xp, yp, tol):
                raise ValueError(
                    f"Sheet-metal flange self-intersects in 3D: bend face {cyl_f} "
                    f"pierces planar face {plane_f}."
                )
        elif abs(d0) <= tol and abs(d1) <= tol:
            if _point_strictly_inside_plane_face(
                model, plane_f, 0.5 * (p0 + p1), op, xp, yp, tol
            ):
                raise ValueError(
                    f"Sheet-metal flange self-intersects in 3D: bend face {cyl_f} "
                    f"intersects planar face {plane_f}."
                )
    # Test sampled arc circles at v0, v_mid, v1 against plane_f.
    for v_val in (v0, 0.5 * (v0 + v1), v1):
        c3 = orig + v_val * axis
        a_c = r * float(np.dot(np_vec, e1))
        b_c = r * float(np.dot(np_vec, e2))
        rhs = dp - float(np.dot(np_vec, c3))
        amp = math.hypot(a_c, b_c)
        if amp > 1.0e-12 and abs(rhs) <= amp + tol:
            ratio = float(np.clip(rhs / amp, -1.0, 1.0))
            phi = math.atan2(b_c, a_c)
            delta = math.acos(ratio)
            for cand in (phi + delta, phi - delta):
                k_shift = math.floor((u0 - cand) / (2.0 * math.pi))
                for k in (k_shift, k_shift + 1, k_shift + 2):
                    u_hit = cand + k * 2.0 * math.pi
                    if u0 + 1.0e-9 < u_hit < u1 - 1.0e-9:
                        p_hit = c3 + r * (math.cos(u_hit) * e1 + math.sin(u_hit) * e2)
                        if _point_strictly_inside_plane_face(
                            model, plane_f, p_hit, op, xp, yp, tol
                        ):
                            raise ValueError(
                                f"Sheet-metal flange self-intersects in 3D: bend face {cyl_f} "
                                f"crosses planar face {plane_f}."
                            )


def _check_cylinder_cylinder_collision_3d(
    model: BRepModel, fa: int, fb: int, tol: float, /
) -> None:
    """Detect 3D self-intersection between two non-concentric cylindrical bend faces."""
    pa, pb = model.patches[fa], model.patches[fb]
    if not isinstance(pa, CylinderPatch) or not isinstance(pb, CylinderPatch):
        return
    oa = np.asarray(pa.origin, dtype=np.float64)
    ob = np.asarray(pb.origin, dtype=np.float64)
    axa = np.asarray(pa.axis, dtype=np.float64)
    axb = np.asarray(pb.axis, dtype=np.float64)
    axa_u = axa / float(np.linalg.norm(axa))
    axb_u = axb / float(np.linalg.norm(axb))
    ra = float(np.asarray(pa.radius, dtype=np.float64))
    rb = float(np.asarray(pb.radius, dtype=np.float64))
    # Skip concentric inner/outer pairs of the same bend.
    if abs(float(np.dot(axa_u, axb_u))) >= 1.0 - _NORMAL_TOL:
        delta = ob - oa
        perp = delta - float(np.dot(delta, axa_u)) * axa_u
        if float(np.linalg.norm(perp)) <= _LENGTH_TOL * max(1.0, ra, rb):
            return
    # If two outer/inner bend cylinders meet at the same base corner seam edge
    # bending in opposite directions (e.g. UP + DOWN on an L-blank corner), their
    # planar flanges are still checked separately for 3D collision while allowing
    # opposite-direction corner bends to reach flat-pattern overlap checks.
    fa_verts = {
        v
        for lp in model.geometry.face_loops[fa]
        for c in lp
        for v in model.geometry.edge_vertices[model.geometry.coedge_edges[c]]
    }
    fb_verts = {
        v
        for lp in model.geometry.face_loops[fb]
        for c in lp
        for v in model.geometry.edge_vertices[model.geometry.coedge_edges[c]]
    }
    # Check whether a single linear thickness edge directly connects a vertex of fa to fb.
    if not (fa_verts & fb_verts):
        pts_m = np.asarray(model.geometry.vertex_points, dtype=np.float64)
        for e_i, (ev0, ev1) in enumerate(model.geometry.edge_vertices):
            if (ev0 in fa_verts and ev1 in fb_verts) or (
                ev1 in fa_verts and ev0 in fb_verts
            ):
                # Opposite-direction corner seam: both bends attach to the same corner thickness edge.
                c_idx = model.geometry.edge_curves[e_i]
                if c_idx >= 0 and isinstance(
                    model.geometry.curves[c_idx], (LineCurve, ExactLineCurve)
                ):
                    seam_dir = pts_m[ev1] - pts_m[ev0]
                    seam_len = float(np.linalg.norm(seam_dir))
                    if seam_len > 0.0:
                        seam_u = seam_dir / seam_len
                        if (
                            abs(float(np.dot(seam_u, axa_u))) <= 1.0e-4
                            and abs(float(np.dot(seam_u, axb_u))) <= 1.0e-4
                        ):
                            return
    ua0, ua1, va0, va1 = _cylinder_uv_bounds(model, fa)
    ub0, ub1, vb0, vb1 = _cylinder_uv_bounds(model, fb)
    e1a = np.asarray(pa.first_axis, dtype=np.float64)
    e2a = np.asarray(pa.second_axis, dtype=np.float64)
    e1b = np.asarray(pb.first_axis, dtype=np.float64)
    e2b = np.asarray(pb.second_axis, dtype=np.float64)
    axb_norm_sq = float(np.dot(axb, axb))

    # Evaluate signed radial distance from sampled curves on fa to cylinder fb.
    us = np.linspace(ua0, ua1, 13, dtype=np.float64)
    vs = np.linspace(va0, va1, 9, dtype=np.float64)
    grid_pts = np.empty((len(us), len(vs), 3), dtype=np.float64)
    grid_vals = np.empty((len(us), len(vs)), dtype=np.float64)
    v_margin = 1.0e-6 * max(1.0, abs(vb1 - vb0))
    u_margin = 1.0e-6 * max(1.0, abs(ub1 - ub0))

    def _point_strictly_in_cyl_b_patch(pt_3d: np.ndarray) -> bool:
        rel_b = pt_3d - ob
        vb_p = float(np.dot(rel_b, axb)) / axb_norm_sq
        if not (vb0 + v_margin < vb_p < vb1 - v_margin):
            return False
        perp_b = rel_b - vb_p * axb
        if float(np.linalg.norm(perp_b)) <= 1.0e-12:
            return False
        u_p = math.atan2(float(np.dot(perp_b, e2b)), float(np.dot(perp_b, e1b)))
        k_sh = math.floor((ub0 - u_p) / (2.0 * math.pi))
        return any(
            ub0 + u_margin < u_p + k * 2.0 * math.pi < ub1 - u_margin
            for k in (k_sh, k_sh + 1, k_sh + 2)
        )

    for i, u_v in enumerate(us):
        rad_a = ra * (math.cos(float(u_v)) * e1a + math.sin(float(u_v)) * e2a)
        for j, v_v in enumerate(vs):
            pt = oa + float(v_v) * axa + rad_a
            grid_pts[i, j] = pt
            rel_b = pt - ob
            vb_p = float(np.dot(rel_b, axb)) / axb_norm_sq
            perp_b = rel_b - vb_p * axb
            r_p = float(np.linalg.norm(perp_b))
            grid_vals[i, j] = r_p - rb
            if abs(r_p - rb) <= tol * 100.0 and _point_strictly_in_cyl_b_patch(pt):
                raise ValueError(
                    f"Sheet-metal flange self-intersects in 3D: bends ({fa}, {fb}) collide."
                )
    # Detect sign crossing across cylinder fb surface where the crossing point itself
    # lies strictly inside fb's (u, v) patch (not a shared corner boundary vertex).
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            for (i0, j0), (i1, j1) in (
                ((i, j), (i + 1, j)),
                ((i, j), (i, j + 1)),
                ((i + 1, j), (i + 1, j + 1)),
                ((i, j + 1), (i + 1, j + 1)),
                ((i, j), (i + 1, j + 1)),
            ):
                d0, d1 = float(grid_vals[i0, j0]), float(grid_vals[i1, j1])
                if d0 * d1 < -tol * tol:
                    t_c = d0 / (d0 - d1)
                    p_cross = grid_pts[i0, j0] + t_c * (
                        grid_pts[i1, j1] - grid_pts[i0, j0]
                    )
                    if _point_strictly_in_cyl_b_patch(p_cross):
                        raise ValueError(
                            f"Sheet-metal flange self-intersects in 3D: bends ({fa}, {fb}) intersect."
                        )


def _verify_flange_solid_no_collision(
    model: BRepModel,
    check_faces: set[int],
    modified_planar_faces: set[int],
    /,
) -> None:
    """Verify a sheet-metal flange solid has valid trims, no 3D collisions, and positive volume."""
    for f_idx in sorted(modified_planar_faces):
        if isinstance(model.patches[f_idx], PlanePatch):
            _check_plane_face_loops_valid_2d(model, f_idx)

    n_faces = len(model.patches)
    aabbs = [_face_aabb_3d(model, i) for i in range(n_faces)]
    pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    char_len = (
        max(1.0e-12, float(np.max(np.max(pts, axis=0) - np.min(pts, axis=0))))
        if pts.size > 0
        else 1.0
    )
    tol = 1.0e-9 * char_len
    face_edges = [set(model.topology.face_edges[i]) for i in range(n_faces)]
    face_verts = [
        {v for e in face_edges[i] for v in model.geometry.edge_vertices[e]}
        for i in range(n_faces)
    ]

    for fa in range(n_faces):
        lo_a, hi_a = aabbs[fa]
        pa = model.patches[fa]
        for fb in range(fa + 1, n_faces):
            if fa not in check_faces and fb not in check_faces:
                continue
            lo_b, hi_b = aabbs[fb]
            if np.any(hi_a + tol < lo_b) or np.any(hi_b + tol < lo_a):
                continue
            pb = model.patches[fb]
            shared_e = face_edges[fa] & face_edges[fb]
            shared_v = face_verts[fa] & face_verts[fb]
            if isinstance(pa, PlanePatch) and isinstance(pb, PlanePatch):
                _check_plane_plane_collision_3d(model, fa, fb, shared_e, shared_v, tol)
            elif isinstance(pa, CylinderPatch) and isinstance(pb, PlanePatch):
                _check_cylinder_plane_collision_3d(model, fa, fb, shared_e, tol)
            elif isinstance(pa, PlanePatch) and isinstance(pb, CylinderPatch):
                _check_cylinder_plane_collision_3d(model, fb, fa, shared_e, tol)
            elif isinstance(pa, CylinderPatch) and isinstance(pb, CylinderPatch):
                _check_cylinder_cylinder_collision_3d(model, fa, fb, tol)

    mass = brep_mass_properties(model, relative_tolerance=1.0e-3)
    if not mass.status or mass.status[0] != "certified":
        raise ValueError(
            "Sheet-metal flange failed solid volume certification; geometry may self-intersect."
        )
    if float(np.asarray(mass.volume_enclosures[0, 0])) <= 0.0:
        raise ValueError(
            "Sheet-metal flange produced a non-positive or inverted solid volume."
        )


# ---------------------------------------------------------------------------
# Public Operation 1: brep_sheet_flange


@checked
def brep_sheet_flange(
    model: BRepModel,
    base_face: BRepEntityId,
    bend_edge: BRepEntityId,
    spec: SheetMetalBendSpec,
    /,
    *,
    bend_direction: SheetMetalBendDirection = "up",
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-sheet-flange",
) -> SheetMetalFlangeResult:
    """Attach an exact cylindrical bend and planar flange to a sheet-metal solid."""
    direction_ = parse(bend_direction, SheetMetalBendDirection, "bend_direction")
    source_id_ = canonical_identifier(source_id, "source_id")
    _require_single_closed_solid(model, "brep_sheet_flange")

    face_ids = model.face_ids
    if base_face not in face_ids:
        raise ValueError("base_face must belong to the source BRepModel revision.")
    base_idx = face_ids.index(base_face)
    if not isinstance(model.patches[base_idx], PlanePatch):
        raise ValueError("base_face must be a planar face (PlanePatch).")

    edge_ids = model.edge_ids
    if bend_edge not in edge_ids:
        raise ValueError("bend_edge must belong to the source BRepModel revision.")
    edge_idx = edge_ids.index(bend_edge)

    opp_idx, _ = _find_opposite_plane_face(model, base_idx, spec.thickness)
    wall = _inspect_boundary_wall(model, base_idx, opp_idx, edge_idx, spec.thickness)
    existing_bend_count = (
        sum(isinstance(p, (CylinderPatch, ConePatch)) for p in model.patches) // 2
    )

    modified_planar: set[int] = set()
    match spec.relief:
        case "none" | "miter":
            builder, face_map, edge_map, vertex_map = _copy_preserved_model_into_builder(
                model, {wall.wall_face}
            )
            frame = _bend_frame_for_direction(
                direction_,
                verts=(
                    vertex_map[wall.v_b0],
                    vertex_map[wall.v_b1],
                    vertex_map[wall.v_o0],
                    vertex_map[wall.v_o1],
                ),
                edges=(
                    edge_map[wall.edge_bend],
                    edge_map[wall.edge_opp],
                    edge_map[wall.edge_left],
                    edge_map[wall.edge_right],
                ),
                points=(wall.p_b0, wall.p_b1, wall.p_o0, wall.p_o1),
                axes=(wall.u_unit, wall.v_unit, wall.n_unit),
                radii=(
                    spec.inner_radius_exact,
                    spec.inner_radius_exact + wall.thickness_exact,
                ),
            )
            inner_f, outer_f, realized_angle = _attach_bend_and_flange(
                builder,
                frame,
                flange_length_exact=spec.flange_length_exact,
                bend_angle=spec.bend_angle,
                miter_angle=spec.miter_angle if spec.relief == "miter" else 0.0,
            )
            p_line_start, p_line_end = wall.p_b0, wall.p_b1
        case "rectangular":
            (
                builder,
                face_map,
                edge_map,
                vertex_map,
                inner_f,
                outer_f,
                p_line_start,
                p_line_end,
                realized_angle,
            ) = _assemble_rectangular_relief_flange(model, wall, spec, direction_)
            modified_planar.update((face_map[wall.base_face], face_map[wall.opp_face]))
        case _ as unreachable:
            assert_never(unreachable)

    new_model = _finalize_builder_solid(
        builder,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id_,
        tessellation=tessellation,
        assembly_graph=model.geometry.assembly_graph,
        curve_surface_tolerance=model.report.curve_surface_tolerance,
        curve_surface_scale=model.report.curve_surface_scale,
    )
    preserved_target_faces = set(face_map.values())
    added_faces = set(range(len(new_model.patches))) - preserved_target_faces
    _verify_flange_solid_no_collision(
        new_model, added_faces | modified_planar, modified_planar
    )
    graph = _build_flange_association_graph(
        model, new_model, face_map, edge_map, vertex_map, "sheet-flange"
    )
    origin_f, x_f, y_f, _ = _plane_canonical_frame(model, base_idx)
    u_out_f = _to_np3(wall.u_unit)
    u_2d = np.asarray(
        (float(np.dot(u_out_f, x_f)), float(np.dot(u_out_f, y_f))), dtype=np.float64
    )
    p0_rel = _to_np3(p_line_start) - origin_f
    p1_rel = _to_np3(p_line_end) - origin_f
    q0 = np.asarray(
        (float(np.dot(p0_rel, x_f)), float(np.dot(p0_rel, y_f))), dtype=np.float64
    )
    q1 = np.asarray(
        (float(np.dot(p1_rel, x_f)), float(np.dot(p1_rel, y_f))), dtype=np.float64
    )
    actual_r_in = float(spec.inner_radius_exact)
    actual_r_out = float(spec.inner_radius_exact + wall.thickness_exact)
    actual_r_neu = float(
        spec.inner_radius_exact + spec.k_factor_exact * wall.thickness_exact
    )
    bend_allowance = actual_r_neu * realized_angle
    bend_line = SheetMetalBendLine(
        bend_index=existing_bend_count,
        inner_face_id=new_model.face_ids[inner_f],
        outer_face_id=new_model.face_ids[outer_f],
        inner_radius=actual_r_in,
        outer_radius=actual_r_out,
        neutral_radius=actual_r_neu,
        bend_angle=realized_angle,
        bend_allowance=bend_allowance,
        flat_start=jnp.asarray(q0 + 0.5 * bend_allowance * u_2d, dtype=jnp.float64),
        flat_end=jnp.asarray(q1 + 0.5 * bend_allowance * u_2d, dtype=jnp.float64),
        bend_direction=direction_,
    )
    return SheetMetalFlangeResult(
        model=new_model,
        source_model_id=model.source_revision,
        base_face_id=base_face,
        bend_edge_id=bend_edge,
        bend_line=bend_line,
        association_graph=graph,
    )


# ---------------------------------------------------------------------------
# Sheet-Metal Recognition & Developable Unfolding


@dataclass(frozen=True, slots=True)
class _CylinderBendInfo:
    inner_face: int
    outer_face: int
    inner_radius: float
    outer_radius: float
    axis_origin: np.ndarray
    axis_unit: np.ndarray
    angle_low: float
    angle_high: float
    width: float
    bend_angle: float


@dataclass(frozen=True, slots=True)
class _ConeBendInfo:
    inner_face: int
    outer_face: int
    inner_radius_mid: float
    outer_radius_mid: float
    inner_radius_low: float
    inner_radius_high: float
    semi_angle: float
    origin: np.ndarray
    reference_radius: float
    axis_unit: np.ndarray
    slant_length: float
    bend_angle: float


def _cylinder_outward_is_convex(model: BRepModel, face_index: int, /) -> bool:
    patch = model.patches[face_index]
    if not isinstance(patch, CylinderPatch):
        raise TypeError("Expected CylinderPatch.")
    first = np.asarray(patch.first_axis, dtype=np.float64)
    second = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    normal = np.cross(second, axis) * float(_solid_face_sign(model, face_index))
    return float(np.dot(normal, first)) > 0.0


def _cylinder_normal_at_point(
    model: BRepModel, face_index: int, point: np.ndarray, /
) -> np.ndarray:
    patch = model.patches[face_index]
    if not isinstance(patch, CylinderPatch):
        raise TypeError("Expected CylinderPatch.")
    origin = np.asarray(patch.origin, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(np.linalg.norm(axis))
    rel = point - origin
    radial = rel - float(np.dot(rel, axis_unit)) * axis_unit
    radial = radial / float(np.linalg.norm(radial))
    return radial if _cylinder_outward_is_convex(model, face_index) else -radial


def _cone_outward_is_convex(model: BRepModel, face_index: int, /) -> bool:
    patch = model.patches[face_index]
    if not isinstance(patch, ConePatch):
        raise TypeError("Expected ConePatch.")
    first = np.asarray(patch.first_axis, dtype=np.float64)
    second = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    tan_a = math.tan(float(np.asarray(patch.semi_angle, dtype=np.float64)))
    normal = np.cross(second, axis + tan_a * first) * float(
        _solid_face_sign(model, face_index)
    )
    return float(np.dot(normal, first)) > 0.0


def _cone_normal_at_point(
    model: BRepModel, face_index: int, point: np.ndarray, /
) -> np.ndarray:
    patch = model.patches[face_index]
    if not isinstance(patch, ConePatch):
        raise TypeError("Expected ConePatch.")
    origin = np.asarray(patch.origin, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(np.linalg.norm(axis))
    semi = float(np.asarray(patch.semi_angle, dtype=np.float64))
    rel = point - origin
    radial = rel - float(np.dot(rel, axis_unit)) * axis_unit
    radial = radial / float(np.linalg.norm(radial))
    out = math.cos(semi) * radial - math.sin(semi) * axis_unit
    return out if _cone_outward_is_convex(model, face_index) else -out


def _cylinder_uv_bounds(
    model: BRepModel, face_index: int, /
) -> tuple[float, float, float, float]:
    geometry = model.geometry
    patch = model.patches[face_index]
    if not isinstance(patch, CylinderPatch):
        raise TypeError("Expected CylinderPatch.")
    origin = np.asarray(patch.origin, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_norm_sq = float(np.dot(axis, axis))
    bounds = np.asarray(model.parameter_bounds[face_index], dtype=np.float64)
    u_min, u_max = float(bounds[0, 0]), float(bounds[1, 0])
    circle_ranges: list[tuple[float, float]] = []
    v_vals: list[float] = []
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    for coedge in geometry.face_loops[face_index][0]:
        edge = geometry.coedge_edges[coedge]
        c_idx = geometry.edge_curves[edge]
        if c_idx >= 0 and isinstance(geometry.curves[c_idx], CircleCurve):
            circle_ranges.append((float(ranges[edge, 0]), float(ranges[edge, 1])))
        for vid in geometry.edge_vertices[edge]:
            v_vals.append(float(np.dot(pts[vid] - origin, axis)) / axis_norm_sq)
    if circle_ranges:
        u_min = min(r[0] for r in circle_ranges)
        u_max = max(r[1] for r in circle_ranges)
    if not v_vals:
        raise ValueError(f"Cylinder face {face_index} has no boundary vertices.")
    return u_min, u_max, min(v_vals), max(v_vals)


def _face_axial_interval_3d(
    model: BRepModel, face_index: int, origin: np.ndarray, axis_unit: np.ndarray, /
) -> tuple[float, float]:
    pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    z_vals = [
        float(np.dot(pts[v] - origin, axis_unit))
        for loop in model.geometry.face_loops[face_index]
        for ce in loop
        for v in model.geometry.edge_vertices[model.geometry.coedge_edges[ce]]
    ]
    if not z_vals:
        raise ValueError(f"Face {face_index} has no boundary vertices.")
    return min(z_vals), max(z_vals)


def _angular_radial_span_matches(
    e1_a: np.ndarray,
    e2_a: np.ndarray,
    ua0: float,
    ua1: float,
    e1_b: np.ndarray,
    e2_b: np.ndarray,
    ub0: float,
    ub1: float,
    /,
) -> bool:
    """Verify two coaxial revolution arcs span the same 3D radial angular interval."""
    if abs((ub1 - ub0) - (ua1 - ua0)) > _NORMAL_TOL:
        return False
    mid_a = math.cos(0.5 * (ua0 + ua1)) * e1_a + math.sin(0.5 * (ua0 + ua1)) * e2_a
    mid_b = math.cos(0.5 * (ub0 + ub1)) * e1_b + math.sin(0.5 * (ub0 + ub1)) * e2_b
    if float(np.dot(mid_a, mid_b)) < 1.0 - 1.0e-4:
        return False
    a0 = math.cos(ua0) * e1_a + math.sin(ua0) * e2_a
    a1 = math.cos(ua1) * e1_a + math.sin(ua1) * e2_a
    b0 = math.cos(ub0) * e1_b + math.sin(ub0) * e2_b
    b1 = math.cos(ub1) * e1_b + math.sin(ub1) * e2_b
    direct = (
        float(np.dot(a0, b0)) >= 1.0 - 1.0e-4 and float(np.dot(a1, b1)) >= 1.0 - 1.0e-4
    )
    swapped = (
        float(np.dot(a0, b1)) >= 1.0 - 1.0e-4 and float(np.dot(a1, b0)) >= 1.0 - 1.0e-4
    )
    return direct or swapped


def _cylinders_match_pair(
    model: BRepModel,
    idx_a: int,
    idx_b: int,
    thickness: float,
    /,
) -> bool:
    pa, pb = model.patches[idx_a], model.patches[idx_b]
    if not isinstance(pa, CylinderPatch) or not isinstance(pb, CylinderPatch):
        return False
    conv_a = _cylinder_outward_is_convex(model, idx_a)
    if conv_a == _cylinder_outward_is_convex(model, idx_b):
        return False
    oa, ob = (
        np.asarray(pa.origin, dtype=np.float64),
        np.asarray(pb.origin, dtype=np.float64),
    )
    axa, axb = (
        np.asarray(pa.axis, dtype=np.float64),
        np.asarray(pb.axis, dtype=np.float64),
    )
    axa_len, axb_len = float(np.linalg.norm(axa)), float(np.linalg.norm(axb))
    axa_u, axb_u = axa / axa_len, axb / axb_len
    if abs(float(np.dot(axa_u, axb_u))) < 1.0 - _NORMAL_TOL:
        return False
    ra, rb = (
        float(np.asarray(pa.radius, dtype=np.float64)),
        float(np.asarray(pb.radius, dtype=np.float64)),
    )
    delta_o = ob - oa
    perp_o = delta_o - float(np.dot(delta_o, axa_u)) * axa_u
    if float(np.linalg.norm(perp_o)) > _LENGTH_TOL * max(1.0, ra):
        return False
    r_in, r_out = (rb, ra) if conv_a else (ra, rb)
    if abs((r_out - r_in) - thickness) > _LENGTH_TOL * max(1.0, thickness):
        return False
    ua0, ua1, _, _ = _cylinder_uv_bounds(model, idx_a)
    ub0, ub1, _, _ = _cylinder_uv_bounds(model, idx_b)
    za0, za1 = _face_axial_interval_3d(model, idx_a, oa, axa_u)
    zb0, zb1 = _face_axial_interval_3d(model, idx_b, oa, axa_u)
    wa = za1 - za0
    tol_z = _LENGTH_TOL * max(1.0, wa)
    if abs(zb0 - za0) > tol_z or abs(zb1 - za1) > tol_z:
        return False
    e1_a = np.asarray(pa.first_axis, dtype=np.float64)
    e2_a = np.asarray(pa.second_axis, dtype=np.float64)
    e1_b = np.asarray(pb.first_axis, dtype=np.float64)
    e2_b = np.asarray(pb.second_axis, dtype=np.float64)
    return _angular_radial_span_matches(e1_a, e2_a, ua0, ua1, e1_b, e2_b, ub0, ub1)


def _pair_concentric_cylinders(
    model: BRepModel, thickness: float, /
) -> tuple[dict[int, _CylinderBendInfo], set[int]]:
    cyl_faces = [i for i, p in enumerate(model.patches) if isinstance(p, CylinderPatch)]
    used: set[int] = set()
    by_face: dict[int, _CylinderBendInfo] = {}
    for idx_a in cyl_faces:
        if idx_a in used:
            continue
        partner = next(
            (
                idx_b
                for idx_b in cyl_faces
                if idx_b != idx_a
                and idx_b not in used
                and _cylinders_match_pair(model, idx_a, idx_b, thickness)
            ),
            None,
        )
        if partner is None:
            raise ValueError(
                f"CylinderPatch face {idx_a} has no concentric partner separated by "
                f"sheet thickness {thickness}."
            )
        used.update((idx_a, partner))
        conv_a = _cylinder_outward_is_convex(model, idx_a)
        inner_f, outer_f = (partner, idx_a) if conv_a else (idx_a, partner)
        p_in, p_out = model.patches[inner_f], model.patches[outer_f]
        if not isinstance(p_in, CylinderPatch) or not isinstance(p_out, CylinderPatch):
            raise RuntimeError("Concentric bend pair must remain CylinderPatch.")
        u0, u1, v0, v1 = _cylinder_uv_bounds(model, inner_f)
        ax_in = np.asarray(p_in.axis, dtype=np.float64)
        ax_len = float(np.linalg.norm(ax_in))
        bend_angle = u1 - u0
        if not (0.0 < bend_angle < math.pi):
            raise ValueError(f"Cylindrical bend angle {bend_angle} must lie in (0, pi).")
        info = _CylinderBendInfo(
            inner_face=inner_f,
            outer_face=outer_f,
            inner_radius=float(np.asarray(p_in.radius, dtype=np.float64)),
            outer_radius=float(np.asarray(p_out.radius, dtype=np.float64)),
            axis_origin=np.asarray(p_in.origin, dtype=np.float64) + v0 * ax_in,
            axis_unit=ax_in / ax_len,
            angle_low=u0,
            angle_high=u1,
            width=(v1 - v0) * ax_len,
            bend_angle=bend_angle,
        )
        by_face[inner_f] = info
        by_face[outer_f] = info
    return by_face, used


def _cones_match_pair(
    model: BRepModel, idx_a: int, idx_b: int, thickness: float, /
) -> bool:
    pa, pb = model.patches[idx_a], model.patches[idx_b]
    if not isinstance(pa, ConePatch) or not isinstance(pb, ConePatch):
        return False
    conv_a = _cone_outward_is_convex(model, idx_a)
    if conv_a == _cone_outward_is_convex(model, idx_b):
        return False
    oa, ob = (
        np.asarray(pa.origin, dtype=np.float64),
        np.asarray(pb.origin, dtype=np.float64),
    )
    axa = np.asarray(pa.axis, dtype=np.float64)
    axb = np.asarray(pb.axis, dtype=np.float64)
    axa_len, axb_len = float(np.linalg.norm(axa)), float(np.linalg.norm(axb))
    if axa_len <= 0.0 or axb_len <= 0.0:
        return False
    axa_u, axb_u = axa / axa_len, axb / axb_len
    axis_dot = float(np.dot(axa_u, axb_u))
    if abs(axis_dot) < 1.0 - _NORMAL_TOL:
        return False
    axis_sign = 1.0 if axis_dot > 0.0 else -1.0
    semi_a = float(np.asarray(pa.semi_angle, dtype=np.float64))
    semi_b = float(np.asarray(pb.semi_angle, dtype=np.float64))
    # Verify semi-angle sign matches axis polarity (parallel axes -> same sign,
    # antiparallel axes -> opposite sign).
    if abs(semi_b - axis_sign * semi_a) > _NORMAL_TOL:
        return False
    ra0 = float(np.asarray(pa.reference_radius, dtype=np.float64))
    delta_o = ob - oa
    z_shift = float(np.dot(delta_o, axa_u))
    if float(np.linalg.norm(delta_o - z_shift * axa_u)) > _LENGTH_TOL * max(1.0, ra0):
        return False
    rb_at_a0 = float(
        np.asarray(pb.reference_radius, dtype=np.float64)
    ) - z_shift * math.tan(semi_a)
    r_in0, r_out0 = (rb_at_a0, ra0) if conv_a else (ra0, rb_at_a0)
    if abs((r_out0 - r_in0) * math.cos(semi_a) - thickness) > _LENGTH_TOL * max(
        1.0, thickness
    ):
        return False
    # Verify overlapping/matching axial & angular extents (normal offset shifts z by t*sin(semi)).
    za0, za1 = _face_axial_interval_3d(model, idx_a, oa, axa_u)
    zb0, zb1 = _face_axial_interval_3d(model, idx_b, oa, axa_u)
    z_offset_expected = thickness * math.sin(semi_a) * (1.0 if conv_a else -1.0)
    tol_z = _LENGTH_TOL * max(1.0, za1 - za0, thickness)
    if (
        abs((zb0 - za0) - z_offset_expected) > tol_z
        or abs((zb1 - za1) - z_offset_expected) > tol_z
    ):
        # Also allow planar-capped coaxial frustums whose axial spans match directly.
        if abs(zb0 - za0) > tol_z or abs(zb1 - za1) > tol_z:
            return False
    ba = np.asarray(model.parameter_bounds[idx_a], dtype=np.float64)
    bb = np.asarray(model.parameter_bounds[idx_b], dtype=np.float64)
    e1_a = np.asarray(pa.first_axis, dtype=np.float64)
    e2_a = np.asarray(pa.second_axis, dtype=np.float64)
    e1_b = np.asarray(pb.first_axis, dtype=np.float64)
    e2_b = np.asarray(pb.second_axis, dtype=np.float64)
    return _angular_radial_span_matches(
        e1_a,
        e2_a,
        float(ba[0, 0]),
        float(ba[1, 0]),
        e1_b,
        e2_b,
        float(bb[0, 0]),
        float(bb[1, 0]),
    )


def _pair_concentric_cones(
    model: BRepModel, thickness: float, /
) -> tuple[dict[int, _ConeBendInfo], set[int]]:
    cone_faces = [i for i, p in enumerate(model.patches) if isinstance(p, ConePatch)]
    used: set[int] = set()
    by_face: dict[int, _ConeBendInfo] = {}
    for idx_a in cone_faces:
        if idx_a in used:
            continue
        partner = next(
            (
                idx_b
                for idx_b in cone_faces
                if idx_b != idx_a
                and idx_b not in used
                and _cones_match_pair(model, idx_a, idx_b, thickness)
            ),
            None,
        )
        if partner is None:
            raise ValueError(
                f"ConePatch face {idx_a} has no concentric partner separated by "
                f"sheet thickness {thickness}."
            )
        used.update((idx_a, partner))
        conv_a = _cone_outward_is_convex(model, idx_a)
        inner_f, outer_f = (partner, idx_a) if conv_a else (idx_a, partner)
        p_in = model.patches[inner_f]
        if not isinstance(p_in, ConePatch):
            raise RuntimeError("Concentric cone pair must remain ConePatch.")
        b_in = np.asarray(model.parameter_bounds[inner_f], dtype=np.float64)
        u0, u1 = float(b_in[0, 0]), float(b_in[1, 0])
        axis_arr = np.asarray(p_in.axis, dtype=np.float64)
        axis_unit = axis_arr / float(np.linalg.norm(axis_arr))
        origin = np.asarray(p_in.origin, dtype=np.float64)
        z0, z1 = _face_axial_interval_3d(model, inner_f, origin, axis_unit)
        semi = float(np.asarray(p_in.semi_angle, dtype=np.float64))
        r_ref = float(np.asarray(p_in.reference_radius, dtype=np.float64))
        r_low = r_ref + z0 * math.tan(semi)
        r_high = r_ref + z1 * math.tan(semi)
        r_mid = 0.5 * (r_low + r_high)
        bend_angle = u1 - u0
        if not (0.0 < bend_angle < math.pi):
            raise ValueError(f"Conical bend angle {bend_angle} must lie in (0, pi).")
        info = _ConeBendInfo(
            inner_face=inner_f,
            outer_face=outer_f,
            inner_radius_mid=r_mid,
            outer_radius_mid=r_mid + thickness / math.cos(semi),
            inner_radius_low=r_low,
            inner_radius_high=r_high,
            semi_angle=semi,
            origin=origin,
            reference_radius=r_ref,
            axis_unit=axis_unit,
            slant_length=abs(z1 - z0) / math.cos(semi),
            bend_angle=bend_angle,
        )
        by_face[inner_f] = info
        by_face[outer_f] = info
    return by_face, used


def _edge_endpoints_3d(
    model: BRepModel, edge_index: int, /
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    v0, v1 = model.geometry.edge_vertices[edge_index]
    return pts[v0], pts[v1]


def _tangent_bend_neighbors(
    model: BRepModel,
    skin_top: int,
    cyl_by_face: dict[int, _CylinderBendInfo],
    cone_by_face: dict[int, _ConeBendInfo],
    /,
) -> list[tuple[int, int, _CylinderBendInfo | _ConeBendInfo]]:
    n_skin = _plane_outward_normal(model, skin_top)
    results: list[tuple[int, int, _CylinderBendInfo | _ConeBendInfo]] = []
    for edge in model.topology.face_edges[skin_top]:
        incident = _edge_incident_faces(model, edge)
        if len(incident) != 2:
            continue
        other = incident[1] if incident[0] == skin_top else incident[0]
        p0, p1 = _edge_endpoints_3d(model, edge)
        mid = 0.5 * (p0 + p1)
        if other in cyl_by_face:
            if (
                float(np.dot(n_skin, _cylinder_normal_at_point(model, other, mid)))
                > 1.0 - 1.0e-4
            ):
                results.append((edge, other, cyl_by_face[other]))
        elif other in cone_by_face:
            if (
                float(np.dot(n_skin, _cone_normal_at_point(model, other, mid)))
                > 1.0 - 1.0e-4
            ):
                results.append((edge, other, cone_by_face[other]))
    return results


def _find_bend_exit_skin(
    model: BRepModel, bend_face: int, entry_edge: int, /
) -> tuple[int, int]:
    is_cyl = isinstance(model.patches[bend_face], CylinderPatch)
    matches: list[tuple[int, int]] = []
    for edge in model.topology.face_edges[bend_face]:
        if edge == entry_edge:
            continue
        c_idx = model.geometry.edge_curves[edge]
        if c_idx < 0 or not isinstance(
            model.geometry.curves[c_idx], (LineCurve, ExactLineCurve)
        ):
            continue
        incident = _edge_incident_faces(model, edge)
        if len(incident) != 2:
            continue
        other = incident[1] if incident[0] == bend_face else incident[0]
        if not isinstance(model.patches[other], PlanePatch):
            continue
        p0, p1 = _edge_endpoints_3d(model, edge)
        mid = 0.5 * (p0 + p1)
        n_bend = (
            _cylinder_normal_at_point(model, bend_face, mid)
            if is_cyl
            else _cone_normal_at_point(model, bend_face, mid)
        )
        if float(np.dot(_plane_outward_normal(model, other), n_bend)) > 1.0 - 1.0e-4:
            matches.append((edge, other))
    if len(matches) != 1:
        raise ValueError(
            f"Developable bend face {bend_face} must terminate at one tangent planar flange."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Flat-Pattern 2D Polygon & Annular-Sector Union & Solid Construction


@dataclass(frozen=True, slots=True)
class _FlatArcInfo:
    center: _Pt2
    radius: float
    ccw: bool


@dataclass(frozen=True, slots=True)
class _FlatBoundaryEdge:
    start: _Pt2
    end: _Pt2
    arc: _FlatArcInfo | None = None


def _ensure_ccw_2d(poly: list[_Pt2], /) -> list[_Pt2]:
    if _polygon_signed_area_2d(np.asarray(poly, dtype=np.float64)) < 0.0:
        return list(reversed(poly))
    return poly


def _snap_2d(point: _Pt2, anchors: list[_Pt2], tol: float = 1.0e-9, /) -> _Pt2:
    for anchor in anchors:
        if math.hypot(point[0] - anchor[0], point[1] - anchor[1]) <= tol:
            return anchor
    return point


def _point_on_segment_strict_2d(
    p: _Pt2, a: _Pt2, b: _Pt2, tol: float = 1.0e-9, /
) -> float | None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= 0.0:
        return None
    seg_len = math.sqrt(len_sq)
    param_tol = min(1.0e-6, tol / max(seg_len, 1.0e-15))
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq
    if not (param_tol < t < 1.0 - param_tol):
        return None
    if math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy)) <= tol:
        return t
    return None


def _point_to_segment_dist_2d(p: _Pt2, a: _Pt2, b: _Pt2, /) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _point_strictly_in_polygon_2d(pt: _Pt2, poly: list[_Pt2], tol: float, /) -> bool:
    """Return True iff ``pt`` lies strictly inside ``poly`` (at distance > tol from edges)."""
    px, py = pt
    n = len(poly)
    if n < 3:
        return False
    inside = False
    for idx in range(n):
        a = poly[idx]
        b = poly[(idx + 1) % n]
        if _point_to_segment_dist_2d(pt, a, b) <= tol:
            return False
        x0, y0 = a
        x1, y1 = b
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _segments_proper_cross_2d(
    a0: _Pt2, a1: _Pt2, b0: _Pt2, b1: _Pt2, tol: float, /
) -> bool:
    """Return True iff open segments (a0, a1) and (b0, b1) cross strictly in their interiors."""
    if (
        max(a0[0], a1[0]) + tol < min(b0[0], b1[0])
        or max(b0[0], b1[0]) + tol < min(a0[0], a1[0])
        or max(a0[1], a1[1]) + tol < min(b0[1], b1[1])
        or max(b0[1], b1[1]) + tol < min(a0[1], a1[1])
    ):
        return False
    adx, ady = a1[0] - a0[0], a1[1] - a0[1]
    bdx, bdy = b1[0] - b0[0], b1[1] - b0[1]
    la = math.hypot(adx, ady)
    lb = math.hypot(bdx, bdy)
    if la <= tol or lb <= tol:
        return False
    c1 = adx * (b0[1] - a0[1]) - ady * (b0[0] - a0[0])
    c2 = adx * (b1[1] - a0[1]) - ady * (b1[0] - a0[0])
    c3 = bdx * (a0[1] - b0[1]) - bdy * (a0[0] - b0[0])
    c4 = bdx * (a1[1] - b0[1]) - bdy * (a1[0] - b0[0])
    eps_a = tol * la
    eps_b = tol * lb
    return ((c1 > eps_a and c2 < -eps_a) or (c1 < -eps_a and c2 > eps_a)) and (
        (c3 > eps_b and c4 < -eps_b) or (c3 < -eps_b and c4 > eps_b)
    )


def _collinear_same_dir_overlap_2d(
    a0: _Pt2, a1: _Pt2, b0: _Pt2, b1: _Pt2, tol: float, /
) -> bool:
    """Return True iff collinear segments share positive length in the SAME direction."""
    adx, ady = a1[0] - a0[0], a1[1] - a0[1]
    bdx, bdy = b1[0] - b0[0], b1[1] - b0[1]
    la = math.hypot(adx, ady)
    lb = math.hypot(bdx, bdy)
    if la <= tol or lb <= tol:
        return False
    ux, uy = adx / la, ady / la
    # Must point in the same direction (dot > 0) and be collinear.
    if (ux * bdx + uy * bdy) <= 0.0:
        return False
    if abs(ux * bdy - uy * bdx) > 1.0e-7 * lb:
        return False
    perp0 = abs((b0[0] - a0[0]) * (-uy) + (b0[1] - a0[1]) * ux)
    perp1 = abs((b1[0] - a0[0]) * (-uy) + (b1[1] - a0[1]) * ux)
    if perp0 > tol * 10.0 or perp1 > tol * 10.0:
        return False
    t0 = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy
    t1 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy
    ov_lo = max(0.0, min(t0, t1))
    ov_hi = min(la, max(t0, t1))
    return (ov_hi - ov_lo) > tol * 10.0


def _ear_interior_point_2d(poly: list[_Pt2], tol: float, /) -> _Pt2 | None:
    """Return a guaranteed interior point of a simple CCW polygon via ear finding."""
    n = len(poly)
    if n < 3:
        return None
    for i in range(n):
        a, b, c = poly[(i - 1) % n], poly[i], poly[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross <= tol * tol:
            continue
        cand = ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0)
        if _point_strictly_in_polygon_2d(cand, poly, tol):
            return cand
    return None


def _polygons_overlap_2d(poly_a: list[_Pt2], poly_b: list[_Pt2], tol: float, /) -> bool:
    """True 2D open-interior overlap detector between two CCW simple polygons."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return False
    ax_lo = min(p[0] for p in poly_a)
    ax_hi = max(p[0] for p in poly_a)
    ay_lo = min(p[1] for p in poly_a)
    ay_hi = max(p[1] for p in poly_a)
    bx_lo = min(p[0] for p in poly_b)
    bx_hi = max(p[0] for p in poly_b)
    by_lo = min(p[1] for p in poly_b)
    by_hi = max(p[1] for p in poly_b)
    if (
        ax_hi <= bx_lo + tol
        or bx_hi <= ax_lo + tol
        or ay_hi <= by_lo + tol
        or by_hi <= ay_lo + tol
    ):
        return False
    na, nb = len(poly_a), len(poly_b)
    # 1. Edge-edge proper crossings and same-direction collinear overlaps.
    for i in range(na):
        a0, a1 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            b0, b1 = poly_b[j], poly_b[(j + 1) % nb]
            if _segments_proper_cross_2d(a0, a1, b0, b1, tol):
                return True
            if _collinear_same_dir_overlap_2d(a0, a1, b0, b1, tol):
                return True
    # 2. Vertices and edge midpoints strictly inside the opposite polygon.
    for i in range(na):
        a0, a1 = poly_a[i], poly_a[(i + 1) % na]
        if _point_strictly_in_polygon_2d(a0, poly_b, tol):
            return True
        mid = (0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1]))
        if _point_strictly_in_polygon_2d(mid, poly_b, tol):
            return True
    for j in range(nb):
        b0, b1 = poly_b[j], poly_b[(j + 1) % nb]
        if _point_strictly_in_polygon_2d(b0, poly_a, tol):
            return True
        mid = (0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]))
        if _point_strictly_in_polygon_2d(mid, poly_a, tol):
            return True
    # 3. Ear interior points (catches identical or vertex-coincident contained polygons).
    ear_a = _ear_interior_point_2d(poly_a, tol)
    if ear_a is not None and _point_strictly_in_polygon_2d(ear_a, poly_b, tol):
        return True
    ear_b = _ear_interior_point_2d(poly_b, tol)
    if ear_b is not None and _point_strictly_in_polygon_2d(ear_b, poly_a, tol):
        return True
    return False


def _loop_is_simple_2d(loop: list[_Pt2], tol: float, /) -> bool:
    """Return True iff a closed 2D polygon loop has no non-adjacent self-intersections."""
    n = len(loop)
    if n < 3:
        return False
    for i in range(n):
        a0, a1 = loop[i], loop[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            b0, b1 = loop[j], loop[(j + 1) % n]
            if _segments_proper_cross_2d(a0, a1, b0, b1, tol):
                return False
            if (
                _point_to_segment_dist_2d(a0, b0, b1) <= tol
                or _point_to_segment_dist_2d(a1, b0, b1) <= tol
                or _point_to_segment_dist_2d(b0, a0, a1) <= tol
                or _point_to_segment_dist_2d(b1, a0, a1) <= tol
            ):
                return False
    return True


def _sample_piece_polygon_2d(edges: list[_FlatBoundaryEdge], /) -> list[_Pt2]:
    """Sample a straight/arc flat piece into a dense CCW 2D polygon for overlap checking."""
    pts: list[_Pt2] = []
    for edge in edges:
        if edge.arc is None:
            pts.append(edge.start)
        else:
            cx, cy = edge.arc.center
            r = edge.arc.radius
            a0 = math.atan2(edge.start[1] - cy, edge.start[0] - cx)
            a1 = math.atan2(edge.end[1] - cy, edge.end[0] - cx)
            sweep = (
                (a1 - a0) % (2.0 * math.pi)
                if edge.arc.ccw
                else -((a0 - a1) % (2.0 * math.pi))
            )
            n_seg = 16
            for k in range(n_seg):
                ang = a0 + sweep * (k / n_seg)
                pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return _ensure_ccw_2d(pts)


def _piece_signed_area_2d(edges: list[_FlatBoundaryEdge], /) -> float:
    area = 0.0
    for edge in edges:
        x0, y0 = edge.start
        x1, y1 = edge.end
        if edge.arc is None:
            area += 0.5 * (x0 * y1 - y0 * x1)
        else:
            cx, cy = edge.arc.center
            r = edge.arc.radius
            a0 = math.atan2(y0 - cy, x0 - cx)
            a1 = math.atan2(y1 - cy, x1 - cx)
            dtheta = (
                (a1 - a0) % (2.0 * math.pi)
                if edge.arc.ccw
                else -((a0 - a1) % (2.0 * math.pi))
            )
            area += 0.5 * r * r * dtheta + 0.5 * (cx * (y1 - y0) - cy * (x1 - x0))
    return area


def _char_length_from_pieces(pieces: list[list[_FlatBoundaryEdge]], /) -> float:
    xs = [pt[0] for piece in pieces for e in piece for pt in (e.start, e.end)]
    ys = [pt[1] for piece in pieces for e in piece for pt in (e.start, e.end)]
    if not xs:
        return 1.0
    return max(1.0e-12, max(xs) - min(xs), max(ys) - min(ys))


def _canonicalize_and_split_piece_edges(
    pieces: list[list[_FlatBoundaryEdge]], snap_tol: float, /
) -> tuple[list[list[_FlatBoundaryEdge]], list[_FlatBoundaryEdge]]:
    # Deterministic vertex snapping: sort all unique raw coordinates before building anchors.
    raw_pts = sorted({pt for piece in pieces for e in piece for pt in (e.start, e.end)})
    canonical: list[_Pt2] = []
    for pt in raw_pts:
        if _snap_2d(pt, canonical, snap_tol) == pt:
            canonical.append(pt)

    snapped_pieces: list[list[_FlatBoundaryEdge]] = []
    for piece in pieces:
        snapped: list[_FlatBoundaryEdge] = []
        for edge in piece:
            s_pt = _snap_2d(edge.start, canonical, snap_tol)
            e_pt = _snap_2d(edge.end, canonical, snap_tol)
            if s_pt != e_pt:
                snapped.append(_FlatBoundaryEdge(s_pt, e_pt, edge.arc))
        if _piece_signed_area_2d(snapped) < 0.0:
            snapped = [
                _FlatBoundaryEdge(
                    e.end,
                    e.start,
                    None
                    if e.arc is None
                    else _FlatArcInfo(e.arc.center, e.arc.radius, not e.arc.ccw),
                )
                for e in reversed(snapped)
            ]
        snapped_pieces.append(snapped)

    half_edges: list[_FlatBoundaryEdge] = []
    for piece in snapped_pieces:
        for edge in piece:
            if edge.arc is not None:
                half_edges.append(edge)
                continue
            a, b = edge.start, edge.end
            splits = [
                (t, pt)
                for pt in canonical
                if pt != a
                and pt != b
                and (t := _point_on_segment_strict_2d(pt, a, b, snap_tol)) is not None
            ]
            splits.sort(key=lambda item: item[0])
            chain = [a, *(item[1] for item in splits), b]
            for seg_i in range(len(chain) - 1):
                if chain[seg_i] != chain[seg_i + 1]:
                    half_edges.append(_FlatBoundaryEdge(chain[seg_i], chain[seg_i + 1]))
    return snapped_pieces, half_edges


def _extract_single_boundary_edges(
    half_edges: list[_FlatBoundaryEdge], /
) -> list[_FlatBoundaryEdge]:
    line_counts: dict[_Seg2, int] = {}
    arc_edges: list[_FlatBoundaryEdge] = []
    for edge in half_edges:
        if edge.arc is not None:
            arc_edges.append(edge)
            continue
        a, b = edge.start, edge.end
        rev = (b, a)
        if line_counts.get(rev, 0) > 0:
            line_counts[rev] -= 1
            if line_counts[rev] == 0:
                del line_counts[rev]
        else:
            line_counts[(a, b)] = line_counts.get((a, b), 0) + 1
    remaining: list[_FlatBoundaryEdge] = [
        _FlatBoundaryEdge(a, b)
        for (a, b), count in line_counts.items()
        for _ in range(count)
    ]
    remaining.extend(arc_edges)
    if not remaining:
        raise ValueError("Unfolded flat pattern produced an empty boundary.")
    outgoing: dict[_Pt2, list[_FlatBoundaryEdge]] = {}
    for edge in remaining:
        outgoing.setdefault(edge.start, []).append(edge)
    if any(len(targets) != 1 for targets in outgoing.values()):
        raise ValueError(
            "Unfolded flat pattern boundary is non-manifold or self-intersecting."
        )
    start_edge = remaining[0]
    ordered: list[_FlatBoundaryEdge] = [start_edge]
    current = start_edge.end
    while current != start_edge.start:
        if current not in outgoing:
            raise ValueError("Unfolded flat pattern boundary failed to close cleanly.")
        nxt = outgoing[current][0]
        ordered.append(nxt)
        if len(ordered) > len(remaining) + 1:
            raise ValueError("Unfolded flat pattern boundary failed to close cleanly.")
        current = nxt.end
    if len(ordered) != len(remaining):
        raise ValueError(
            "Unfolded flat pattern disconnected into multiple boundary loops."
        )
    return ordered


def _simplify_collinear_edges(
    edges: list[_FlatBoundaryEdge], /
) -> list[_FlatBoundaryEdge]:
    simplified = list(edges)
    changed = True
    while changed and len(simplified) > 3:
        changed = False
        m = len(simplified)
        for idx in range(m):
            e_prev = simplified[(idx - 1) % m]
            e_curr = simplified[idx]
            if e_prev.arc is not None or e_curr.arc is not None:
                continue
            v1x = e_prev.end[0] - e_prev.start[0]
            v1y = e_prev.end[1] - e_prev.start[1]
            v2x = e_curr.end[0] - e_curr.start[0]
            v2y = e_curr.end[1] - e_curr.start[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if (
                l1 > 0.0
                and l2 > 0.0
                and abs(v1x * v2y - v1y * v2x) <= 1.0e-11 * l1 * l2
                and (v1x * v2x + v1y * v2y) > 0.0
            ):
                merged = _FlatBoundaryEdge(e_prev.start, e_curr.end)
                prev_idx = (idx - 1) % m
                if prev_idx < idx:
                    simplified = [
                        *simplified[:prev_idx],
                        merged,
                        *simplified[idx + 1 :],
                    ]
                else:
                    simplified = [merged, *simplified[1:prev_idx]]
                changed = True
                break
    return simplified


def _merge_flat_pieces(
    pieces: list[list[_FlatBoundaryEdge]], /
) -> list[_FlatBoundaryEdge]:
    char_len = _char_length_from_pieces(pieces)
    snap_tol = 1.0e-9 * char_len
    snapped_pieces, half_edges = _canonicalize_and_split_piece_edges(pieces, snap_tol)

    # True geometric 2D overlap detection across every pair of unfolded pieces.
    sampled_polys = [_sample_piece_polygon_2d(piece) for piece in snapped_pieces]
    overlap_tol = 1.0e-8 * char_len
    for i in range(len(sampled_polys)):
        for j in range(i + 1, len(sampled_polys)):
            if _polygons_overlap_2d(sampled_polys[i], sampled_polys[j], overlap_tol):
                raise ValueError(
                    "Unfolded flat pattern is self-intersecting: flanges overlap in the flat plane."
                )

    ordered = _extract_single_boundary_edges(half_edges)
    simplified = _simplify_collinear_edges(ordered)

    # Verify the merged outer boundary loop is strictly simple and has positive area.
    merged_sampled = _sample_piece_polygon_2d(simplified)
    if not _loop_is_simple_2d(merged_sampled, overlap_tol):
        raise ValueError(
            "Unfolded flat pattern boundary is self-intersecting in the flat plane."
        )
    merged_area = _piece_signed_area_2d(simplified)
    piece_area_sum = sum(abs(_piece_signed_area_2d(piece)) for piece in snapped_pieces)
    if merged_area <= 0.0:
        raise ValueError("Unfolded flat pattern has non-positive area.")
    if abs(merged_area - piece_area_sum) > 1.0e-9 * max(1.0, piece_area_sum):
        raise ValueError(
            "Unfolded flat pattern is self-intersecting: flanges overlap in the flat plane."
        )
    return simplified


def _merge_flat_polygons(polygons: list[list[_Pt2]], /) -> list[_Pt2]:
    pieces: list[list[_FlatBoundaryEdge]] = []
    for poly in polygons:
        ccw = _ensure_ccw_2d(poly)
        n = len(ccw)
        pieces.append([_FlatBoundaryEdge(ccw[i], ccw[(i + 1) % n]) for i in range(n)])
    merged = _merge_flat_pieces(pieces)
    return [edge.start for edge in merged]


def _build_flat_planar_solid(
    boundary: list[_FlatBoundaryEdge],
    origin: np.ndarray,
    x_unit: np.ndarray,
    y_unit: np.ndarray,
    n_out: np.ndarray,
    thickness: float,
    *,
    coordinate_contract: SpatialCoordinateContract,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
    assembly_graph: BRepAssemblyGraph | None = None,
) -> BRepModel:
    u_ex, v_ex, n_ex = _exact_orthonormal_frame(
        _exact3_from_array(x_unit),
        _exact3_from_array(y_unit),
        _exact3_from_array(n_out),
    )
    orig_ex = _exact3_from_array(origin)
    t_ex = Fraction.from_float(float(thickness))
    t_vec = _scale3(-t_ex, n_ex)
    bot_orig_ex = _add3(orig_ex, t_vec)

    n_edges = len(boundary)
    # Build exact 2D vertices; vertices incident to circular arcs (conical bends)
    # are locked onto the exact rational conic endpoints so all B-Rep gaps vanish.
    vert_2d_ex: list[_Vec2F | None] = [None] * n_edges
    arc_exact_data: dict[
        int,
        tuple[_Vec2F, _Vec2F, _Vec2F, Fraction, Fraction, Fraction, bool],
    ] = {}
    for i, edge in enumerate(boundary):
        if edge.arc is None:
            continue
        cx, cy = edge.arc.center
        c_ex: _Vec2F = (Fraction.from_float(cx), Fraction.from_float(cy))
        r_ex = Fraction.from_float(edge.arc.radius)
        a0 = math.atan2(edge.start[1] - cy, edge.start[0] - cx)
        a1 = math.atan2(edge.end[1] - cy, edge.end[0] - cx)
        sweep = (
            (a1 - a0) % (2.0 * math.pi) if edge.arc.ccw else (a0 - a1) % (2.0 * math.pi)
        )
        c0, s0 = _rational_unit_angle(a0)
        e1_2d: _Vec2F = (c0, s0)
        e2_2d: _Vec2F = (-s0, c0) if edge.arc.ccw else (s0, -c0)
        c_sw, s_sw = _rational_cos_sin(sweep)
        p_s: _Vec2F = (c_ex[0] + r_ex * e1_2d[0], c_ex[1] + r_ex * e1_2d[1])
        p_e: _Vec2F = (
            c_ex[0] + r_ex * (c_sw * e1_2d[0] + s_sw * e2_2d[0]),
            c_ex[1] + r_ex * (c_sw * e1_2d[1] + s_sw * e2_2d[1]),
        )
        vert_2d_ex[i] = p_s
        vert_2d_ex[(i + 1) % n_edges] = p_e
        arc_exact_data[i] = (c_ex, e1_2d, e2_2d, r_ex, c_sw, s_sw, edge.arc.ccw)

    poly_ex: list[_Vec2F] = [
        pt_ex
        if pt_ex is not None
        else (
            Fraction.from_float(boundary[i].start[0]),
            Fraction.from_float(boundary[i].start[1]),
        )
        for i, pt_ex in enumerate(vert_2d_ex)
    ]
    top_pts = [
        _add3(orig_ex, _add3(_scale3(px, u_ex), _scale3(py, v_ex))) for px, py in poly_ex
    ]
    bot_pts = [_add3(pt, t_vec) for pt in top_pts]

    builder = _Builder()
    v_top = [builder.vertex(_to_f3(pt), exact_point=pt) for pt in top_pts]
    v_bot = [builder.vertex(_to_f3(pt), exact_point=pt) for pt in bot_pts]

    e_top: list[int] = []
    e_bot: list[int] = []
    cap_pcurves: list[LineCurve | CircleCurve] = []
    arc_wall_specs: dict[
        int,
        tuple[
            CylinderPatch,
            ConicParameterRoot,
            ConicParameterRoot,
            float,
        ],
    ] = {}
    cyl_axis = _scale3(t_ex, n_ex)
    xs: list[float] = [float(pt[0]) for pt in poly_ex]
    ys: list[float] = [float(pt[1]) for pt in poly_ex]

    for i in range(n_edges):
        j = (i + 1) % n_edges
        if i not in arc_exact_data:
            e_top.append(
                builder.edge(_line3(top_pts[i], top_pts[j]), 0.0, 1.0, v_top[i], v_top[j])
            )
            e_bot.append(
                builder.edge(_line3(bot_pts[i], bot_pts[j]), 0.0, 1.0, v_bot[i], v_bot[j])
            )
            cap_pcurves.append(_line2(poly_ex[i], poly_ex[j]))
        else:
            c_ex, e1_2d, e2_2d, r_ex, c_sw, s_sw, _ = arc_exact_data[i]
            c_top_3d = _add3(
                orig_ex, _add3(_scale3(c_ex[0], u_ex), _scale3(c_ex[1], v_ex))
            )
            c_bot_3d = _add3(c_top_3d, t_vec)
            e1_3d = _add3(_scale3(e1_2d[0], u_ex), _scale3(e1_2d[1], v_ex))
            e2_3d = _add3(_scale3(e2_2d[0], u_ex), _scale3(e2_2d[1], v_ex))
            cyl_patch, circ_bot, circ_top = _make_cylinder_and_circles(
                c_bot_3d, c_top_3d, e1_3d, e2_3d, cyl_axis, r_ex
            )
            root0 = ConicParameterRoot(circ_bot, _ONE_F, _ZERO_F, turns=0)
            root1 = ConicParameterRoot(circ_bot, c_sw, s_sw, turns=0)
            ang_val = root1.parameter
            e_top.append(builder.edge(circ_top, 0.0, ang_val, v_top[i], v_top[j]))
            e_bot.append(builder.edge(circ_bot, 0.0, ang_val, v_bot[i], v_bot[j]))
            cap_pcurves.append(
                CircleCurve(
                    _to_f2(c_ex),
                    _to_f2(e1_2d),
                    _to_f2(e2_2d),
                    float(r_ex),
                    center_exact=c_ex,
                    first_axis_exact=e1_2d,
                    second_axis_exact=e2_2d,
                    radius_exact=r_ex,
                )
            )
            arc_wall_specs[i] = (cyl_patch, root0, root1, ang_val)
            rf = float(r_ex)
            xs.extend((float(c_ex[0]) - rf, float(c_ex[0]) + rf))
            ys.extend((float(c_ex[1]) - rf, float(c_ex[1]) + rf))

    e_vert = [
        builder.edge(_line3(bot_pts[i], top_pts[i]), 0.0, 1.0, v_bot[i], v_top[i])
        for i in range(n_edges)
    ]

    cap_bounds = np.asarray(((min(xs), min(ys)), (max(xs), max(ys))), dtype=np.float64)
    builder.face(
        PlanePatch(_to_f3(orig_ex), _to_f3(u_ex), _to_f3(v_ex)),
        cap_bounds,
        1,
        "flat:top",
        [[builder.coedge(e_top[i], 1, cap_pcurves[i]) for i in range(n_edges)]],
    )
    builder.face(
        PlanePatch(_to_f3(bot_orig_ex), _to_f3(u_ex), _to_f3(v_ex)),
        cap_bounds,
        -1,
        "flat:bottom",
        [[builder.coedge(e_bot[i], 1, cap_pcurves[i]) for i in range(n_edges)]],
    )
    wall_bounds = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    for i in range(n_edges):
        j = (i + 1) % n_edges
        if i in arc_wall_specs:
            cyl_patch, root0, root1, ang_val = arc_wall_specs[i]
            _add_bend_cylinder_face(
                builder,
                cyl_patch,
                roots=(root0, root1),
                edges=(e_bot[i], e_vert[j], e_top[i], e_vert[i]),
                start_verts=(v_bot[i], v_top[i]),
                ang_val=ang_val,
                orientation=1,
                tag=f"flat:arc_wall:{i}",
            )
            continue
        wall_patch = PlanePatch(
            _to_f3(bot_pts[i]),
            _to_f3(_sub3(bot_pts[j], bot_pts[i])),
            _to_f3(_sub3(top_pts[i], bot_pts[i])),
        )
        builder.face(
            wall_patch,
            wall_bounds,
            1,
            f"flat:wall:{i}",
            [
                [
                    builder.coedge(e_bot[i], 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                    builder.coedge(e_vert[j], 1, LineCurve((1.0, 0.0), (0.0, 1.0))),
                    builder.coedge(e_top[i], -1, LineCurve((0.0, 1.0), (1.0, 0.0))),
                    builder.coedge(e_vert[i], -1, LineCurve((0.0, 0.0), (0.0, 1.0))),
                ]
            ],
        )
    return _finalize_builder_solid(
        builder,
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        assembly_graph=assembly_graph,
    )


def _rodrigues_rotation(axis_unit: np.ndarray, angle: float, /) -> np.ndarray:
    kx, ky, kz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    k_mat = np.asarray(((0.0, -kz, ky), (kz, 0.0, -kx), (-ky, kx, 0.0)), dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * k_mat
        + (1.0 - math.cos(angle)) * (k_mat @ k_mat)
    )


def _validate_developable_sheet_faces(model: BRepModel, /) -> None:
    for face_idx, patch in enumerate(model.patches):
        if not isinstance(patch, (PlanePatch, CylinderPatch, ConePatch)):
            raise ValueError(
                "brep_unfold requires developable faces (PlanePatch, CylinderPatch, "
                f"ConePatch); face {face_idx} has unsupported carrier {type(patch).__name__}."
            )


def _validate_all_sheet_faces_accounted(
    model: BRepModel,
    skin_faces: set[int],
    bend_faces: set[int],
    cyl_by_face: dict[int, _CylinderBendInfo],
    cone_by_face: dict[int, _ConeBendInfo],
    thickness: float,
    /,
) -> None:
    active_faces = skin_faces | bend_faces
    for face_idx, patch in enumerate(model.patches):
        if face_idx in active_faces:
            continue
        if not isinstance(patch, PlanePatch):
            raise ValueError(
                f"Unaccounted curved face {face_idx} ({type(patch).__name__}) "
                "is not part of the unfolded sheet tree."
            )
        neighbors = {
            other
            for edge in model.topology.face_edges[face_idx]
            for other in _edge_incident_faces(model, edge)
            if other != face_idx
        }
        if not (neighbors & active_faces):
            raise ValueError(
                f"Face {face_idx} is disconnected from the unfolded sheet-metal tree."
            )
        n_wall = _plane_outward_normal(model, face_idx)
        orthogonal_to_skin = any(
            abs(float(np.dot(n_wall, _plane_outward_normal(model, nbr)))) <= _NORMAL_TOL
            for nbr in neighbors
            if nbr in skin_faces
        )
        parallel_to_bend_axis = any(
            abs(
                float(
                    np.dot(
                        n_wall,
                        cyl_by_face[nbr].axis_unit
                        if nbr in cyl_by_face
                        else cone_by_face[nbr].axis_unit,
                    )
                )
            )
            >= 1.0 - _NORMAL_TOL
            for nbr in neighbors
            if nbr in bend_faces
        )
        if not (orthogonal_to_skin or parallel_to_bend_axis):
            raise ValueError(
                f"Face {face_idx} is neither perpendicular to an adjacent sheet skin "
                f"nor a bend end cap (thickness {thickness})."
            )


@dataclass(frozen=True)
class _UnfoldContext:
    flat_origin: np.ndarray
    flat_x: np.ndarray
    flat_y: np.ndarray
    k_val: float
    sheet_t: float


@dataclass(frozen=True)
class _SkinUnfoldState:
    skin_top: int
    n_top: np.ndarray
    rot: np.ndarray
    ref_3d: np.ndarray
    ref_flat: np.ndarray


@dataclass(frozen=True)
class _BendStep:
    entry_edge: int
    exit_edge: int
    bend_face: int
    next_top: int
    bend_info: _CylinderBendInfo | _ConeBendInfo
    bend_index: int


def _unfold_one_bend(
    model: BRepModel,
    state: _SkinUnfoldState,
    step: _BendStep,
    ctx: _UnfoldContext,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[_FlatBoundaryEdge],
    SheetMetalBendLine,
    float,
]:
    """Unroll one cylindrical or conical bend and return exact downstream kinematics + bend line."""
    e0_3d, e1_3d = _edge_endpoints_3d(model, step.entry_edge)
    skin_sign = _solid_face_sign(model, state.skin_top)
    entry_coedge = next(
        c
        for c in model.geometry.face_loops[state.skin_top][0]
        if model.geometry.coedge_edges[c] == step.entry_edge
    )
    dir_ccw = (e1_3d - e0_3d) * float(
        model.geometry.coedge_senses[entry_coedge] * skin_sign
    )
    d_out = np.cross(dir_ccw, state.n_top)
    d_out = d_out / float(np.linalg.norm(d_out))

    x0_raw, x1_raw = _edge_endpoints_3d(model, step.exit_edge)
    bend_info = step.bend_info
    # Match exit endpoints to entry endpoints by axial coordinate along the bend axis
    # (never by dot product with entry direction, which flips on wide-angle conical bends).
    axis_ref = bend_info.axis_unit
    ref_orig = (
        bend_info.axis_origin
        if isinstance(bend_info, _CylinderBendInfo)
        else bend_info.origin
    )
    ze0 = float(np.dot(e0_3d - ref_orig, axis_ref))
    ze1 = float(np.dot(e1_3d - ref_orig, axis_ref))
    zx0 = float(np.dot(x0_raw - ref_orig, axis_ref))
    zx1 = float(np.dot(x1_raw - ref_orig, axis_ref))
    if abs(zx0 - ze0) + abs(zx1 - ze1) <= abs(zx1 - ze0) + abs(zx0 - ze1):
        x0_3d, x1_3d = x0_raw, x1_raw
    else:
        x0_3d, x1_3d = x1_raw, x0_raw

    def to_flat_2d(point_3d: np.ndarray) -> _Pt2:
        rel = point_3d - ctx.flat_origin
        return (float(np.dot(rel, ctx.flat_x)), float(np.dot(rel, ctx.flat_y)))

    q_e0_3d = state.ref_flat + state.rot @ (e0_3d - state.ref_3d)
    q_e1_3d = state.ref_flat + state.rot @ (e1_3d - state.ref_3d)
    d_out_flat_3d = state.rot @ d_out
    direction: SheetMetalBendDirection = (
        "up" if step.bend_face == bend_info.inner_face else "down"
    )
    face_ids = model.face_ids

    if isinstance(bend_info, _CylinderBendInfo):
        r_in, r_out = bend_info.inner_radius, bend_info.outer_radius
        r_neu = r_in + ctx.k_val * ctx.sheet_t
        angle = bend_info.bend_angle
        ba = r_neu * angle
        neutral_area = ba * bend_info.width
        q_x0_3d = q_e0_3d + ba * d_out_flat_3d
        q_x1_3d = q_e1_3d + ba * d_out_flat_3d
        strip_pts = _ensure_ccw_2d(
            [
                to_flat_2d(q_e0_3d),
                to_flat_2d(q_x0_3d),
                to_flat_2d(q_x1_3d),
                to_flat_2d(q_e1_3d),
            ]
        )
        strip_edges = [
            _FlatBoundaryEdge(strip_pts[i], strip_pts[(i + 1) % 4]) for i in range(4)
        ]
        line_start_2d = to_flat_2d(q_e0_3d + 0.5 * ba * d_out_flat_3d)
        line_end_2d = to_flat_2d(q_e1_3d + 0.5 * ba * d_out_flat_3d)
    else:
        cos_a = math.cos(bend_info.semi_angle)
        sin_a = abs(math.sin(bend_info.semi_angle))
        if sin_a <= 1.0e-12:
            raise ValueError("Degenerate zero-semi-angle ConePatch in conical unfold.")
        # Match each entry endpoint (e0_3d, e1_3d) to its true radial distance on the cone.
        r_in_e0 = bend_info.reference_radius + ze0 * math.tan(bend_info.semi_angle)
        r_in_e1 = bend_info.reference_radius + ze1 * math.tan(bend_info.semi_angle)
        r_n_e0 = r_in_e0 + ctx.k_val * ctx.sheet_t / cos_a
        r_n_e1 = r_in_e1 + ctx.k_val * ctx.sheet_t / cos_a
        if r_n_e0 <= 0.0 or r_n_e1 <= 0.0:
            raise ValueError("Conical bend neutral radius must remain strictly positive.")
        r_in = 0.5 * (r_in_e0 + r_in_e1)
        r_out = r_in + ctx.sheet_t / cos_a
        r_neu = r_in + ctx.k_val * ctx.sheet_t / cos_a
        angle = bend_info.bend_angle
        ba = r_neu * angle
        slant_len = float(np.linalg.norm(q_e1_3d - q_e0_3d))
        neutral_area = 0.5 * (r_n_e0 + r_n_e1) * angle * slant_len

        # Exact conical development: circular annular sector with sweep phi = theta * sin(|alpha|).
        l_e0 = r_n_e0 / sin_a
        l_e1 = r_n_e1 / sin_a
        if l_e1 >= l_e0:
            g_unit = (q_e1_3d - q_e0_3d) / slant_len
            apex_flat_3d = q_e0_3d - l_e0 * g_unit
        else:
            g_unit = (q_e0_3d - q_e1_3d) / slant_len
            apex_flat_3d = q_e1_3d - l_e1 * g_unit
        phi = angle * sin_a
        g_exit_flat = math.cos(phi) * g_unit + math.sin(phi) * d_out_flat_3d
        g_mid_flat = math.cos(0.5 * phi) * g_unit + math.sin(0.5 * phi) * d_out_flat_3d
        q_x0_3d = apex_flat_3d + l_e0 * g_exit_flat
        q_x1_3d = apex_flat_3d + l_e1 * g_exit_flat

        apex_2d = to_flat_2d(apex_flat_3d)
        p_e0_2d = to_flat_2d(q_e0_3d)
        p_e1_2d = to_flat_2d(q_e1_3d)
        p_x0_2d = to_flat_2d(q_x0_3d)
        p_x1_2d = to_flat_2d(q_x1_3d)
        # Determine whether sweeping from g_unit toward d_out_flat_3d is CCW in (flat_x, flat_y).
        g2 = (float(np.dot(g_unit, ctx.flat_x)), float(np.dot(g_unit, ctx.flat_y)))
        d2 = (
            float(np.dot(d_out_flat_3d, ctx.flat_x)),
            float(np.dot(d_out_flat_3d, ctx.flat_y)),
        )
        sweep_ccw = (g2[0] * d2[1] - g2[1] * d2[0]) > 0.0
        # Build exact annular sector edges (oriented CCW by _canonicalize_and_split_piece_edges).
        if l_e1 >= l_e0:
            p_lo_e, p_hi_e, p_lo_x, p_hi_x = p_e0_2d, p_e1_2d, p_x0_2d, p_x1_2d
            r_lo, r_hi = l_e0, l_e1
        else:
            p_lo_e, p_hi_e, p_lo_x, p_hi_x = p_e1_2d, p_e0_2d, p_x1_2d, p_x0_2d
            r_lo, r_hi = l_e1, l_e0
        raw_sector = [
            _FlatBoundaryEdge(p_lo_e, p_hi_e),
            _FlatBoundaryEdge(p_hi_e, p_hi_x, _FlatArcInfo(apex_2d, r_hi, sweep_ccw)),
            _FlatBoundaryEdge(p_hi_x, p_lo_x),
            _FlatBoundaryEdge(p_lo_x, p_lo_e, _FlatArcInfo(apex_2d, r_lo, not sweep_ccw)),
        ]
        if _piece_signed_area_2d(raw_sector) < 0.0:
            strip_edges = [
                _FlatBoundaryEdge(
                    e.end,
                    e.start,
                    None
                    if e.arc is None
                    else _FlatArcInfo(e.arc.center, e.arc.radius, not e.arc.ccw),
                )
                for e in reversed(raw_sector)
            ]
        else:
            strip_edges = raw_sector
        line_start_2d = to_flat_2d(apex_flat_3d + l_e0 * g_mid_flat)
        line_end_2d = to_flat_2d(apex_flat_3d + l_e1 * g_mid_flat)

    bend_line = SheetMetalBendLine(
        bend_index=step.bend_index,
        inner_face_id=face_ids[bend_info.inner_face],
        outer_face_id=face_ids[bend_info.outer_face],
        inner_radius=r_in,
        outer_radius=r_out,
        neutral_radius=r_neu,
        bend_angle=angle,
        bend_allowance=ba,
        flat_start=jnp.asarray(line_start_2d, dtype=jnp.float64),
        flat_end=jnp.asarray(line_end_2d, dtype=jnp.float64),
        bend_direction=direction,
    )
    # Exact downstream orthonormal frame alignment mapping (x0->x1, n_next) to (q_x0->q_x1, flat_n).
    # This handles both cylindrical bends and conical in-plane development rotation phi = theta*sin(alpha).
    flat_n = state.rot @ state.n_top
    n_next = _plane_outward_normal(model, step.next_top)
    e_exit_3d = (x1_3d - x0_3d) / float(np.linalg.norm(x1_3d - x0_3d))
    e_exit_flat = (q_x1_3d - q_x0_3d) / float(np.linalg.norm(q_x1_3d - q_x0_3d))
    b_exit_3d = np.cross(n_next, e_exit_3d)
    b_exit_3d = b_exit_3d / float(np.linalg.norm(b_exit_3d))
    b_exit_flat = np.cross(flat_n, e_exit_flat)
    b_exit_flat = b_exit_flat / float(np.linalg.norm(b_exit_flat))
    rot_next = (
        np.column_stack((e_exit_flat, b_exit_flat, flat_n))
        @ np.column_stack((e_exit_3d, b_exit_3d, n_next)).T
    )
    return rot_next, x0_3d, q_x0_3d, strip_edges, bend_line, neutral_area


def _traverse_sheet_unfold(
    model: BRepModel,
    stat_idx: int,
    stat_opp: int,
    cyl_by_face: dict[int, _CylinderBendInfo],
    cone_by_face: dict[int, _ConeBendInfo],
    ctx: _UnfoldContext,
    /,
) -> tuple[
    list[list[_FlatBoundaryEdge]], list[SheetMetalBendLine], float, set[int], set[int]
]:
    pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    stat_p0 = pts[_face_outer_loop_vertices(model, stat_idx)[0]]
    visited_skins: set[int] = {stat_idx, stat_opp}
    visited_bends: set[tuple[int, int]] = set()
    bend_faces_all: set[int] = set()
    flat_pieces: list[list[_FlatBoundaryEdge]] = []
    bend_lines: list[SheetMetalBendLine] = []
    folded_neutral_area = 0.0

    queue: deque[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = deque(
        [(stat_idx, stat_opp, np.eye(3, dtype=np.float64), stat_p0, stat_p0)]
    )
    while queue:
        skin_top, skin_bot, rot, ref_3d, ref_flat = queue.popleft()
        if (
            len(model.geometry.face_loops[skin_top]) > 1
            or len(model.geometry.face_loops[skin_bot]) > 1
        ):
            raise ValueError(
                f"Sheet skin faces ({skin_top}, {skin_bot}) contain interior cutout loops; "
                "interior holes/cutouts are not yet supported by brep_unfold."
            )
        n_top = _plane_outward_normal(model, skin_top)
        skin_area = _plane_face_area(model, skin_top)
        opp_area = _plane_face_area(model, skin_bot)
        if abs(skin_area - opp_area) > 1.0e-6 * max(1.0, skin_area):
            raise ValueError(
                f"Paired sheet skin faces ({skin_top}, {skin_bot}) have mismatched areas."
            )
        folded_neutral_area += skin_area
        poly_2d: list[_Pt2] = []
        for vid in _face_outer_loop_vertices(model, skin_top):
            rel = (ref_flat + rot @ (pts[vid] - ref_3d)) - ctx.flat_origin
            poly_2d.append(
                (float(np.dot(rel, ctx.flat_x)), float(np.dot(rel, ctx.flat_y)))
            )
        ccw_poly = _ensure_ccw_2d(poly_2d)
        n_p = len(ccw_poly)
        flat_pieces.append(
            [_FlatBoundaryEdge(ccw_poly[i], ccw_poly[(i + 1) % n_p]) for i in range(n_p)]
        )
        state = _SkinUnfoldState(skin_top, n_top, rot, ref_3d, ref_flat)

        for entry_edge, bend_face, bend_info in _tangent_bend_neighbors(
            model, skin_top, cyl_by_face, cone_by_face
        ):
            bend_key = (bend_info.inner_face, bend_info.outer_face)
            if bend_key in visited_bends:
                continue
            visited_bends.add(bend_key)
            bend_faces_all.update(bend_key)
            exit_edge, next_top = _find_bend_exit_skin(model, bend_face, entry_edge)
            next_bot, _ = _find_opposite_plane_face(model, next_top, ctx.sheet_t)
            if next_top in visited_skins or next_bot in visited_skins:
                raise ValueError(
                    "Closed bend loop detected: sheet-metal solid contains a cycle "
                    "and cannot be unfolded without a relief cut."
                )
            visited_skins.update((next_top, next_bot))
            step = _BendStep(
                entry_edge, exit_edge, bend_face, next_top, bend_info, len(bend_lines)
            )
            rot_next, x0_3d, q_x0_3d, strip_edges, line, bend_area = _unfold_one_bend(
                model, state, step, ctx
            )
            folded_neutral_area += bend_area
            flat_pieces.append(strip_edges)
            bend_lines.append(line)
            queue.append((next_top, next_bot, rot_next, x0_3d, q_x0_3d))

    return flat_pieces, bend_lines, folded_neutral_area, visited_skins, bend_faces_all


# ---------------------------------------------------------------------------
# Public Operation 2: brep_unfold


@checked
def brep_unfold(
    model: BRepModel,
    stationary_face: BRepEntityId,
    /,
    *,
    k_factor: float = 0.4,
    thickness: float | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-sheet-unfold",
) -> SheetMetalUnfoldResult:
    """Unfold a developable sheet-metal B-Rep into an exact planar flat-pattern solid."""
    source_id_ = canonical_identifier(source_id, "source_id")
    k_val, _ = _exact_real(k_factor, "k_factor")
    if not (0.0 < k_val < 1.0):
        raise ValueError("k_factor must lie strictly in (0.0, 1.0).")
    expected_t = (
        None if thickness is None else positive_finite_float(thickness, "thickness")
    )
    _require_single_closed_solid(model, "brep_unfold")
    _validate_developable_sheet_faces(model)

    face_ids = model.face_ids
    if stationary_face not in face_ids:
        raise ValueError("stationary_face must belong to the source BRepModel revision.")
    stat_idx = face_ids.index(stationary_face)
    if not isinstance(model.patches[stat_idx], PlanePatch):
        raise ValueError("stationary_face must be a planar face (PlanePatch).")

    stat_opp, inferred_t = _find_opposite_plane_face(model, stat_idx, expected_t)
    sheet_t = inferred_t if expected_t is None else expected_t
    cyl_by_face, cyl_set = _pair_concentric_cylinders(model, sheet_t)
    cone_by_face, cone_set = _pair_concentric_cones(model, sheet_t)

    flat_origin, flat_x, flat_y, flat_n = _plane_canonical_frame(model, stat_idx)
    ctx = _UnfoldContext(flat_origin, flat_x, flat_y, k_val, sheet_t)
    (
        flat_pieces,
        bend_lines,
        folded_neutral_area,
        visited_skins,
        bend_faces_all,
    ) = _traverse_sheet_unfold(model, stat_idx, stat_opp, cyl_by_face, cone_by_face, ctx)

    if cyl_set - bend_faces_all or cone_set - bend_faces_all:
        raise ValueError(
            "Model contains developable bend faces disconnected from stationary_face."
        )
    _validate_all_sheet_faces_accounted(
        model, visited_skins, bend_faces_all, cyl_by_face, cone_by_face, sheet_t
    )
    merged_boundary = _merge_flat_pieces(flat_pieces)
    flat_model = _build_flat_planar_solid(
        merged_boundary,
        flat_origin,
        flat_x,
        flat_y,
        flat_n,
        sheet_t,
        coordinate_contract=model.coordinate_contract,
        tessellation=tessellation,
        source_id=source_id_,
        assembly_graph=model.geometry.assembly_graph,
    )
    flat_area = _plane_face_area(flat_model, 0)
    area_rel_err = abs(flat_area - folded_neutral_area) / max(
        folded_neutral_area, 1.0e-30
    )
    if area_rel_err > _AREA_CERT_TOL:
        raise ValueError(
            f"Flat-pattern neutral area parity failed: flat_area={flat_area:.12g}, "
            f"folded_neutral_area={folded_neutral_area:.12g}, rel_err={area_rel_err:.3e}."
        )
    return SheetMetalUnfoldResult(
        flat_model=flat_model,
        source_model_id=model.source_revision,
        stationary_face_id=stationary_face,
        thickness=sheet_t,
        k_factor=k_val,
        bend_lines=tuple(bend_lines),
        flat_area=flat_area,
        folded_neutral_area=folded_neutral_area,
        area_relative_error=area_rel_err,
        flat_volume=flat_area * sheet_t,
    )


__all__ = [
    "SheetMetalBendAllowanceMode",
    "SheetMetalBendDirection",
    "SheetMetalBendLine",
    "SheetMetalBendSpec",
    "SheetMetalFlangeResult",
    "SheetMetalReliefKind",
    "SheetMetalUnfoldResult",
    "brep_sheet_flange",
    "brep_unfold",
]
