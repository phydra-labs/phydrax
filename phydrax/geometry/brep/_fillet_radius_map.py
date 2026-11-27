from __future__ import annotations

import math
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...ein import contract
from .._rational import binary64_dot
from ..design._schema import (
    _ParameterCollector,
    DesignState,
    ParameterBinding,
    ParameterId,
)
from ..surface._g1_multipatch import (
    ExtraordinaryCornerContinuity,
    synthesize_extraordinary_corner_cap,
)
from ._differentiable import (
    _realized_bspline_basis,
    _RealizedBSplineCurve,
    _RealizedBSplineSurfacePatch,
    _RealizedConicCurve,
    _RealizedCylinderPatch,
    _RealizedLineCurve,
    _RealizedPlanePatch,
    AbstractBoundBRepParameterMap,
    AbstractBRepParameterMap,
    BRepParameterGeometry,
)
from ._fillet import BRepBlendUnsupported
from ._model import BRepModel
from ._patches import (
    AbstractSurfacePatch,
    BRepCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from ._planar_blend import planar_blend_parameter_range
from ._rolling_ball import (
    _bspline_basis_row,
    _edge_arc_length,
    _intersect_2d_bsplines,
    _reverse_bspline_curve,
    _RollingBallRealizationSpec,
    BlendProfileMode,
    BlendRadiusLaw,
    CornerBlendStrategy,
)


@final
class PlanarFilletRadiusMap(AbstractBRepParameterMap):
    """Bind one radius to a perpendicular planar-prism fillet realization."""

    source: BRepModel
    reference: BRepModel
    edge_index: int = eqx.field(static=True)
    radius: Array

    def __init__(
        self,
        source: BRepModel,
        edge_index: int,
        radius: float,
        reference: BRepModel,
        /,
    ) -> None:
        if isinstance(edge_index, bool) or not isinstance(edge_index, int):
            raise TypeError("edge_index must be an integer.")
        if edge_index < 0 or edge_index >= len(source.edge_ids):
            raise ValueError("edge_index must reference a source edge.")
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be finite and positive.")
        geometry = reference.geometry
        supported_curves = (CircleCurve, ExactLineCurve, LineCurve)
        supported_pcurves = (*supported_curves, ConicRootLinePCurve)
        if (
            any(index < 0 for index in geometry.edge_curves)
            or any(
                not isinstance(geometry.curves[index], supported_curves)
                for index in geometry.edge_curves
            )
            or any(
                not isinstance(pcurve, supported_pcurves) for pcurve in geometry.pcurves
            )
        ):
            raise BRepBlendUnsupported(
                "planar fillet radius sensitivity requires native line and circle carriers throughout the fixed topology"
            )
        self.source = source
        self.reference = reference
        self.edge_index = edge_index
        self.radius = jnp.asarray(radius, dtype=jnp.float64)

    def compile(
        self, context: _ParameterCollector, model: BRepModel, /
    ) -> AbstractBoundBRepParameterMap:
        if model.model_id != self.reference.model_id:
            raise ValueError("The radius map model must match its source-bound result.")
        if (
            model.coordinate_contract.spatial_id
            != self.source.coordinate_contract.spatial_id
        ):
            raise ValueError(
                "The radius map source and result coordinate contracts differ."
            )
        if model.tessellation is not None:
            raise BRepBlendUnsupported(
                "planar fillet radius sensitivity cannot retain a tessellation fidelity certificate under parameter motion"
            )
        cylinders = tuple(
            index
            for index, patch in enumerate(model.patches)
            if isinstance(patch, CylinderPatch)
        )
        if len(cylinders) != 1:
            raise BRepBlendUnsupported(
                "planar fillet radius map requires one native blend cylinder"
            )
        cylinder_face = cylinders[0]
        geometry = model.geometry
        moving = frozenset(
            vertex
            for loop in geometry.face_loops[cylinder_face]
            for coedge in loop
            for vertex in geometry.edge_vertices[geometry.coedge_edges[coedge]]
        )
        cylinder = model.patches[cylinder_face]
        if not isinstance(cylinder, CylinderPatch):
            raise RuntimeError(
                "The admitted planar fillet cylinder changed carrier type."
            )
        side_faces = tuple(
            face
            for face, patch in enumerate(model.patches)
            if isinstance(patch, PlanePatch)
            and float(
                binary64_dot(np.asarray(patch.first_axis), np.asarray(cylinder.axis))
            )
            == 0.0
            and float(
                binary64_dot(np.asarray(patch.second_axis), np.asarray(cylinder.axis))
            )
            != 0.0
        )
        if not side_faces:
            raise BRepBlendUnsupported(
                "planar fillet radius map has no axial source side faces"
            )
        parameter_range = planar_blend_parameter_range(self.source, self.edge_index, None)
        upper = parameter_range.interval[1]
        if upper is None or upper <= 0.0:
            raise BRepBlendUnsupported(
                "planar fillet radius map lacks a positive certified radius interval"
            )
        radius = context.bind(
            ParameterId(
                f"{self.source.source_revision}:edge:{self.edge_index}:fillet", "radius"
            ),
            self.radius,
            role="length",
            physical_scale=float(np.asarray(self.radius)),
            bounds=(0.0, upper),
        )
        source_geometry = self.source.geometry
        corner = source_geometry.edge_vertices[self.edge_index][0]
        return _BoundPlanarRadiusMap(
            binding=radius,
            model=model,
            reference_radius=self.radius,
            source_corner=source_geometry.vertex_points[corner],
            cylinder_face=cylinder_face,
            moving_vertices=tuple(sorted(moving)),
            side_faces=side_faces,
        )


@final
class _BoundPlanarRadiusMap(AbstractBoundBRepParameterMap):
    binding: ParameterBinding = eqx.field(static=True)
    model: BRepModel
    reference_radius: Array
    source_corner: Array
    cylinder_face: int = eqx.field(static=True)
    moving_vertices: tuple[int, ...] = eqx.field(static=True)
    side_faces: tuple[int, ...] = eqx.field(static=True)

    def realize(self, state: DesignState, /) -> BRepParameterGeometry:
        radius = self.binding.read(state)
        ratio = radius / self.reference_radius
        original = self.model.geometry
        cylinder = self.model.patches[self.cylinder_face]
        if not isinstance(cylinder, CylinderPatch):
            raise RuntimeError("The prepared planar fillet lost its cylinder carrier.")
        axis = cylinder.axis

        def shift(point: Array) -> Array:
            offset = point - self.source_corner
            radial = offset - jnp.sum(offset * axis, axis=-1, keepdims=True) * axis
            return point + (ratio - 1.0) * radial

        vertices = original.vertex_points
        moving = jnp.asarray(self.moving_vertices, dtype=jnp.int32)
        vertices = vertices.at[moving].set(shift(vertices[moving]))
        curves: list[BRepCurve] = []
        ranges = original.edge_ranges
        for edge, source_index in enumerate(original.edge_curves):
            if source_index < 0:
                raise ValueError("Planar fillet radius maps do not admit pole edges.")
            curve = original.curves[source_index]
            first, last = original.edge_vertices[edge]
            start, end = vertices[first], vertices[last]
            match curve:
                case LineCurve():
                    direction = end - start
                    ranges = ranges.at[edge].set(jnp.asarray((0.0, 1.0)))
                    curves.append(
                        _RealizedLineCurve(start, direction, parameter_domain=(0.0, 1.0))
                    )
                case ExactLineCurve():
                    direction = end - start
                    ranges = ranges.at[edge].set(jnp.asarray((0.0, 1.0)))
                    curves.append(
                        _RealizedLineCurve(start, direction, parameter_domain=(0.0, 1.0))
                    )
                case CircleCurve():
                    curves.append(
                        _RealizedConicCurve(
                            "circle",
                            shift(curve.center),
                            curve.first_axis,
                            curve.second_axis,
                            radius,
                            parameter_domain=curve.parameter_domain,
                            period=curve.period,
                            period_symbol=curve.native_period_symbol(),
                        )
                    )
                case _:
                    raise BRepBlendUnsupported(
                        "planar fillet radius map requires native line and circle edge carriers"
                    )
        patches = list(self.model.patches)
        patches[self.cylinder_face] = _RealizedCylinderPatch(
            shift(cylinder.origin),
            cylinder.first_axis,
            cylinder.second_axis,
            cylinder.axis,
            radius,
            periods=cylinder.periods,
            period_symbols=cylinder.native_period_symbols(),
        )
        for face in self.side_faces:
            patch = patches[face]
            if not isinstance(patch, PlanePatch):
                raise RuntimeError("A prepared axial side face lost its plane carrier.")
            edge = original.coedge_edges[original.face_loops[face][0][0]]
            curve = curves[original.edge_curves[edge]]
            if not isinstance(curve, _RealizedLineCurve):
                raise RuntimeError("A planar fillet side lost its generating line.")
            patches[face] = _RealizedPlanePatch(
                curve.origin, patch.first_axis, patch.second_axis
            )
        pcurves = list(original.pcurves)
        bounds = self.model.parameter_bounds
        for face, patch in enumerate(patches):
            if not isinstance(patch, (PlanePatch, _RealizedPlanePatch)):
                continue
            plane_origin = patch.origin
            plane_first_axis = patch.first_axis
            plane_second_axis = patch.second_axis
            for loop in original.face_loops[face]:
                for coedge in loop:
                    edge = original.coedge_edges[coedge]
                    curve = curves[original.edge_curves[edge]]
                    first, last = original.edge_vertices[edge]

                    def chart(point: Array) -> Array:
                        difference = point - plane_origin
                        return jnp.stack(
                            (
                                jnp.sum(difference * plane_first_axis)
                                / jnp.sum(plane_first_axis**2),
                                jnp.sum(difference * plane_second_axis)
                                / jnp.sum(plane_second_axis**2),
                            ),
                            axis=-1,
                        )

                    match curve:
                        case _RealizedLineCurve():
                            uv_first, uv_last = (
                                chart(vertices[first]),
                                chart(vertices[last]),
                            )
                            template = pcurves[coedge]
                            width = ranges[edge, 1] - ranges[edge, 0]
                            if not isinstance(template, (LineCurve, ExactLineCurve)):
                                raise BRepBlendUnsupported(
                                    "planar fillet line trim lost its affine chart carrier"
                                )
                            pcurves[coedge] = _RealizedLineCurve(
                                uv_first,
                                (uv_last - uv_first) / width,
                                parameter_domain=(0.0, 1.0),
                            )
                        case _RealizedConicCurve(kind="circle"):
                            template = pcurves[coedge]
                            if not isinstance(template, CircleCurve):
                                raise BRepBlendUnsupported(
                                    "planar fillet circular trim lost its native circle carrier"
                                )
                            pcurves[coedge] = _RealizedConicCurve(
                                "circle",
                                chart(curve.center),
                                jnp.stack(
                                    (
                                        jnp.sum(curve.first_axis * patch.first_axis),
                                        jnp.sum(curve.first_axis * patch.second_axis),
                                    )
                                ),
                                jnp.stack(
                                    (
                                        jnp.sum(curve.second_axis * patch.first_axis),
                                        jnp.sum(curve.second_axis * patch.second_axis),
                                    )
                                ),
                                radius,
                                parameter_domain=template.parameter_domain,
                                period=template.period,
                                period_symbol=template.native_period_symbol(),
                            )

                        case _:
                            raise BRepBlendUnsupported(
                                "planar fillet radius map requires native line and circle trim carriers"
                            )
            if face in self.side_faces:
                edge = original.coedge_edges[original.face_loops[face][0][0]]
                bounds = bounds.at[face, 1, 0].set(ranges[edge, 1])
        for face, patch in enumerate(patches):
            if not isinstance(patch, _RealizedCylinderPatch):
                continue
            for loop in original.face_loops[face]:
                for coedge in loop:
                    template = original.pcurves[coedge]
                    match template:
                        case LineCurve():
                            pcurves[coedge] = _RealizedLineCurve(
                                template.origin,
                                template.direction,
                                parameter_domain=template.parameter_domain,
                            )
                        case ExactLineCurve():
                            pcurves[coedge] = _RealizedLineCurve(
                                template.first,
                                template.last - template.first,
                                parameter_domain=template.parameter_domain,
                            )
                        case ConicRootLinePCurve():
                            pcurves[coedge] = _RealizedLineCurve(
                                jnp.stack((template.angle, template.height_origin)),
                                jnp.stack(
                                    (
                                        jnp.zeros_like(template.angle),
                                        template.height_direction,
                                    )
                                ),
                                parameter_domain=template.parameter_range,
                            )
                        case _:
                            raise BRepBlendUnsupported(
                                "planar fillet cylinder trims require native line carriers"
                            )
        return BRepParameterGeometry(
            patches=tuple(patches),
            source_geometry=original,
            parameter_bounds=bounds,
            orientation=self.model.orientation,
            trim_domains=self.model.trim_domains,
            triangle_parameters=None,
            source_patches=self.model.patches,
            vertex_points=vertices,
            curves=tuple(curves),
            pcurves=tuple(pcurves),
            edge_ranges=ranges,
        )


# ---------------------------------------------------------------------------
# Differentiable Rolling-Ball, Variable-Radius, Chamfer & Corner Parameter Map
# ---------------------------------------------------------------------------


def _jax_surface_differential(
    patch: AbstractSurfacePatch, uv: Array, /
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Pure-JAX point, partials, unit normal, and normal partials of patch at uv."""
    pt = patch.evaluate(uv)
    jac = jax.jacfwd(patch.evaluate)(uv)
    su = jac[:, 0]
    sv = jac[:, 1]
    hess = jax.jacfwd(jax.jacfwd(patch.evaluate))(uv)
    suu = hess[:, 0, 0]
    suv = hess[:, 0, 1]
    svv = hess[:, 1, 1]
    m = jnp.cross(su, sv)
    mlen = jnp.linalg.norm(m)
    n = m / mlen
    mu = jnp.cross(suu, sv) + jnp.cross(su, suv)
    mv = jnp.cross(suv, sv) + jnp.cross(su, svv)
    nu = (mu - jnp.dot(n, mu) * n) / mlen
    nv = (mv - jnp.dot(n, mv) * n) / mlen
    return pt, su, sv, suu, suv, svv, n, nu, nv


def _jax_normal_curvature(
    su: Array,
    sv: Array,
    suu: Array,
    suv: Array,
    svv: Array,
    n: Array,
    sign: float,
    t_hat: Array,
    /,
) -> Array:
    e_ff = jnp.dot(su, su)
    f_ff = jnp.dot(su, sv)
    g_ff = jnp.dot(sv, sv)
    det = e_ff * g_ff - f_ff * f_ff
    b0 = jnp.dot(t_hat, su)
    b1 = jnp.dot(t_hat, sv)
    du = (g_ff * b0 - f_ff * b1) / det
    dv = (e_ff * b1 - f_ff * b0) / det
    denom = e_ff * du * du + 2.0 * f_ff * du * dv + g_ff * dv * dv
    l_sf = jnp.dot(suu, n)
    m_sf = jnp.dot(suv, n)
    k_sf = jnp.dot(svv, n)
    numer = l_sf * du * du + 2.0 * m_sf * du * dv + k_sf * dv * dv
    return sign * numer / denom


def _jax_quartic_arc_2d(theta: Array, /) -> Array:
    """Pure-JAX differentiable symmetric G1-exact degree-4 circular arc (shape (5, 2))."""
    h = 0.5 * theta
    q0 = jnp.stack((jnp.cos(h), -jnp.sin(h)))
    t0 = jnp.stack((jnp.sin(h), jnp.cos(h)))
    # Fit on 9 interior points using 4 unrolled Gauss-Newton steps!
    us = jnp.linspace(0.05, 0.5, 9, dtype=jnp.float64)
    basis = jnp.stack(
        [math.comb(4, i) * (us**i) * ((1.0 - us) ** (4 - i)) for i in range(5)],
        axis=1,
    )

    def make_ctrl(params: Array) -> Array:
        a_v, x2_v = params[0], params[1]
        q1 = q0 + a_v * t0
        q2 = jnp.stack((x2_v, jnp.asarray(0.0, dtype=jnp.float64)))
        q3 = jnp.stack((q1[0], -q1[1]))
        q4 = jnp.stack((q0[0], -q0[1]))
        return jnp.stack((q0, q1, q2, q3, q4), axis=0)

    def residual(params: Array) -> Array:
        pts = basis @ make_ctrl(params)
        return jnp.sum(pts * pts, axis=1) - 1.0

    params = jnp.stack((0.35 * theta, 1.0 / jnp.cos(0.25 * theta)))
    for _ in range(5):
        r = residual(params)
        j_mat = jax.jacfwd(residual)(params)
        jtj = j_mat.T @ j_mat + 1.0e-14 * jnp.eye(2, dtype=jnp.float64)
        step = jnp.linalg.solve(jtj, j_mat.T @ r)
        params = params - step
    return make_ctrl(params)


def _jax_rational_arc_to_quartic(p0: Array, p1: Array, p2: Array, w1: Array, /) -> Array:
    """Pure-JAX conversion of rational quadratic arc (p0, p1, p2, w1) -> degree-4 (5, 3)."""
    cos_half = jnp.clip(w1, 1.0e-6, 1.0 - 1.0e-12)
    theta = 2.0 * jnp.arccos(cos_half)
    d1 = p1 - p0
    d2 = p2 - p1
    t0 = d1 / jnp.linalg.norm(d1)
    t1 = d2 / jnp.linalg.norm(d2)
    chord = p2 - p0
    chord_len = jnp.linalg.norm(chord)
    rho = chord_len / (2.0 * jnp.sin(0.5 * theta))
    mid_arc = (p0 + 2.0 * w1 * p1 + p2) / (2.0 + 2.0 * w1)
    mid_chord = 0.5 * (p0 + p2)
    bisector = mid_arc - mid_chord
    e_x = bisector / jnp.linalg.norm(bisector)
    e_y_raw = chord / chord_len
    e_y_orth = e_y_raw - jnp.dot(e_y_raw, e_x) * e_x
    e_y = e_y_orth / jnp.linalg.norm(e_y_orth)
    center = mid_arc - rho * e_x
    q2d = _jax_quartic_arc_2d(theta)
    ctrl3 = center[None, :] + rho * (
        q2d[:, 0:1] * e_x[None, :] + q2d[:, 1:2] * e_y[None, :]
    )
    leg0 = jnp.dot(ctrl3[1] - p0, t0)
    leg1 = jnp.dot(p2 - ctrl3[3], t1)
    return jnp.stack((p0, p0 + leg0 * t0, ctrl3[2], p2 - leg1 * t1, p2), axis=0)


def _jax_solve_rb_station(
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    sign1: float,
    sign2: float,
    profile: BlendProfileMode,
    quartic: bool,
    r_val: Array,
    dr_val: Array,
    e_p: Array,
    e_dp: Array,
    e_d2p: Array,
    q0: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve one rolling-ball station with 3 unrolled exact Newton steps in pure JAX.

    Returns ``(uv1 (2,), uv2 (2,), cross_pts (num_u, 3), cross_w (num_u,))``.
    """
    r1 = sign1 * r_val
    r2 = sign2 * r_val

    def rb_system(q: Array) -> tuple[Array, Array]:
        p1, s1u, s1v, _, _, _, n1, n1u, n1v = _jax_surface_differential(surf1, q[:2])
        p2, s2u, s2v, _, _, _, n2, n2u, n2v = _jax_surface_differential(surf2, q[2:])
        c1 = p1 + r1 * n1
        c2 = p2 + r2 * n2
        c1u = s1u + r1 * n1u
        c1v = s1v + r1 * n1v
        c2u = s2u + r2 * n2u
        c2v = s2v + r2 * n2v
        f_top = c1 - c2
        f3 = jnp.dot(c1 - e_p, e_dp)
        f_vec = jnp.concatenate((f_top, f3[None]))
        j_top = jnp.stack((c1u, c1v, -c2u, -c2v), axis=1)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        j_bot = jnp.stack((jnp.dot(c1u, e_dp), jnp.dot(c1v, e_dp), zero, zero))
        jac = jnp.concatenate((j_top, j_bot[None, :]), axis=0)
        return f_vec, jac

    q = q0
    for _ in range(3):
        f_vec, jac = rb_system(q)
        dq = jnp.linalg.solve(jac, f_vec)
        q = q - dq

    p1, s1u, s1v, s1uu, s1uv, s1vv, n1, n1u, n1v = _jax_surface_differential(surf1, q[:2])
    p2, s2u, s2v, s2uu, s2uv, s2vv, n2, n2u, n2v = _jax_surface_differential(surf2, q[2:])
    spine = 0.5 * ((p1 + r1 * n1) + (p2 + r2 * n2))

    # Exact implicit differentiation along spine parameter s!
    _, jac = rb_system(q)
    neg_dg_top = -dr_val * (sign1 * n1 - sign2 * n2)
    term3 = sign1 * dr_val * n1 - e_dp
    neg_dg_3 = -(jnp.dot(term3, e_dp) + jnp.dot(spine - e_p, e_d2p))
    neg_dg = jnp.concatenate((neg_dg_top, neg_dg_3[None]))
    dq_ds = jnp.linalg.solve(jac, neg_dg)
    dp1 = s1u * dq_ds[0] + s1v * dq_ds[1]
    dspine = dp1 + sign1 * dr_val * n1 + r1 * (n1u * dq_ds[0] + n1v * dq_ds[1])
    speed_c = jnp.linalg.norm(dspine)
    t_c = dspine / speed_c
    d_shift = -(r_val * dr_val) / speed_c
    rho = jnp.sqrt(r_val * r_val - d_shift * d_shift)
    center_m = spine + d_shift * t_c
    r1_vec = p1 - center_m
    r2_vec = p2 - center_m
    e1 = r1_vec / rho
    e2 = r2_vec / rho
    cos_theta = jnp.clip(jnp.dot(e1, e2), -1.0 + 1.0e-12, 1.0 - 1.0e-12)
    w1 = jnp.sqrt(0.5 * (1.0 + cos_theta))
    q_int = center_m + (r1_vec + r2_vec) / (1.0 + cos_theta)

    if profile == "circular_g1":
        if quartic:
            pts = _jax_rational_arc_to_quartic(p1, q_int, p2, w1)
            wts = jnp.ones((5,), dtype=jnp.float64)
            return q[:2], q[2:], pts, wts
        pts = jnp.stack((p1, q_int, p2), axis=0)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        wts = jnp.stack((one, w1, one))
        return q[:2], q[2:], pts, wts

    # Quintic G2 cross-section matching cad_blend.cpp lines 1887-1923
    t1_raw = q_int - p1
    t2_raw = p2 - q_int
    leg = jnp.linalg.norm(t1_raw)
    t1_hat = t1_raw / leg
    t2_hat = t2_raw / jnp.linalg.norm(t2_raw)
    theta = jnp.arccos(cos_theta)
    leg_eff = jnp.minimum(leg, 0.75 * rho * theta)
    a_step = leg_eff / 3.0
    b_step = 2.0 * a_step
    alpha = 5.0 * a_step
    kn1 = _jax_normal_curvature(s1u, s1v, s1uu, s1uv, s1vv, n1, sign1, t1_hat)
    kn2 = _jax_normal_curvature(s2u, s2v, s2uu, s2uv, s2vv, n2, sign2, t2_hat)
    n_off1 = (alpha * alpha * kn1) / 20.0
    n_off2 = (alpha * alpha * kn2) / 20.0
    pts = jnp.stack(
        (
            p1,
            p1 + a_step * t1_hat,
            p1 + b_step * t1_hat + n_off1 * (sign1 * n1),
            p2 - b_step * t2_hat + n_off2 * (sign2 * n2),
            p2 - a_step * t2_hat,
            p2,
        ),
        axis=0,
    )
    wts = jnp.ones((6,), dtype=jnp.float64)
    return q[:2], q[2:], pts, wts


def _jax_solve_chamfer_station(
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    d1: Array,
    d2: Array,
    e_p: Array,
    e_dp: Array,
    q0: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve one chamfer contact station with 3 unrolled 2D Newton steps per surface."""

    def solve_one(
        surf: AbstractSurfacePatch, dist: Array, uv_init: Array
    ) -> tuple[Array, Array]:
        d2_target = dist * dist
        uv = uv_init
        for _ in range(3):
            pt = surf.evaluate(uv)
            jac = jax.jacfwd(surf.evaluate)(uv)
            su, sv = jac[:, 0], jac[:, 1]
            diff = pt - e_p
            f0 = jnp.dot(diff, diff) - d2_target
            f1 = jnp.dot(diff, e_dp)
            j00 = 2.0 * jnp.dot(diff, su)
            j01 = 2.0 * jnp.dot(diff, sv)
            j10 = jnp.dot(su, e_dp)
            j11 = jnp.dot(sv, e_dp)
            det = j00 * j11 - j01 * j10
            du = (j11 * f0 - j01 * f1) / det
            dv = (j00 * f1 - j10 * f0) / det
            uv = uv - jnp.stack((du, dv))
        return uv, surf.evaluate(uv)

    uv1, p1 = solve_one(surf1, d1, q0[:2])
    uv2, p2 = solve_one(surf2, d2, q0[2:])
    pts = jnp.stack((p1, p2), axis=0)
    wts = jnp.ones((2,), dtype=jnp.float64)
    return uv1, uv2, pts, wts


def _jax_eval_bspline_curve_and_deriv(
    ctrl: Array, knots: Array, degree: int, s: Array, /
) -> tuple[Array, Array]:
    n = ctrl.shape[0]

    def eval_one(t: Array) -> Array:
        b = _realized_bspline_basis(knots, degree, n, t)
        return jnp.sum(b[:, None] * ctrl, axis=0)

    return eval_one(s), jax.jacfwd(eval_one)(s)


def _jax_intersect_2d_bsplines(
    ctrl1: Array,
    knots1: Array,
    deg1: int,
    ctrl2: Array,
    knots2: Array,
    deg2: int,
    s1_0: Array,
    s2_0: Array,
    /,
) -> tuple[Array, Array, Array]:
    """3 unrolled pure-JAX Newton steps for 2D B-spline rail intersection."""
    s1, s2 = s1_0, s2_0
    for _ in range(3):
        p1, dp1 = _jax_eval_bspline_curve_and_deriv(ctrl1, knots1, deg1, s1)
        p2, dp2 = _jax_eval_bspline_curve_and_deriv(ctrl2, knots2, deg2, s2)
        diff = p1 - p2
        det = dp1[0] * (-dp2[1]) - (-dp2[0]) * dp1[1]
        ds1 = ((-dp2[1]) * diff[0] - (-dp2[0]) * diff[1]) / det
        ds2 = (dp1[0] * diff[1] - dp1[1] * diff[0]) / det
        s1 = s1 - ds1
        s2 = s2 - ds2
    p1, _ = _jax_eval_bspline_curve_and_deriv(ctrl1, knots1, deg1, s1)
    p2, _ = _jax_eval_bspline_curve_and_deriv(ctrl2, knots2, deg2, s2)
    return s1, s2, 0.5 * (p1 + p2)


def _jax_eval_ribbon_at_v(
    ctrl: Array, weights: Array, v_knots: Array, v_deg: int, v_val: Array, /
) -> tuple[Array, Array]:
    """Return polynomial/rational u-slice control points and d/dv at v_val."""
    nv = ctrl.shape[1]

    def eval_slice(t: Array) -> Array:
        b = _realized_bspline_basis(v_knots, v_deg, nv, t)
        wb = weights * b[None, :]
        denom = jnp.sum(wb, axis=1, keepdims=True)
        return jnp.sum(wb[:, :, None] * ctrl, axis=1) / denom

    return eval_slice(v_val), jax.jacfwd(eval_slice)(v_val)


def _jax_reparam_ribbon_v(
    ctrl: Array,
    weights: Array,
    orig_v_knots: Array,
    v_deg: int,
    s_start: Array,
    s_end: Array,
    target_greville: Array,
    target_mat_inv: Array,
    /,
) -> tuple[Array, Array]:
    """Reparameterize ribbon (ctrl, weights) from [s_start, s_end] onto target_v_knots."""
    nv_orig = ctrl.shape[1]
    s_eval = s_start + target_greville * (s_end - s_start)
    b_mat = jax.vmap(lambda t: _realized_bspline_basis(orig_v_knots, v_deg, nv_orig, t))(
        s_eval
    )  # (nv_target, nv_orig)
    # Homogeneous evaluation along v:
    w_eval = contract("tj,uj->ut", b_mat, weights)
    hw_eval = contract("tj,ujc->utc", b_mat, ctrl * weights[:, :, None])
    # Refit on target_v_knots via prefactored target_mat_inv!
    new_w = contract("ij,uj->ui", target_mat_inv, w_eval)
    new_hw = contract("ij,ujc->uic", target_mat_inv, hw_eval)
    return new_hw / new_w[:, :, None], new_w


def _plane_uv_jax(patch: PlanePatch, point: Array, /) -> Array:
    diff = point - patch.origin
    return jnp.stack(
        (
            jnp.dot(diff, patch.first_axis) / jnp.dot(patch.first_axis, patch.first_axis),
            jnp.dot(diff, patch.second_axis)
            / jnp.dot(patch.second_axis, patch.second_axis),
        )
    )


def _bernstein_elevation_jax(from_deg: int, to_deg: int, /) -> Array:
    if from_deg == to_deg:
        return jnp.eye(from_deg + 1, dtype=jnp.float64)
    delta = to_deg - from_deg
    mat = np.zeros((to_deg + 1, from_deg + 1), dtype=np.float64)
    for row in range(to_deg + 1):
        denom = math.comb(to_deg, row)
        for col in range(max(0, row - delta), min(from_deg, row) + 1):
            mat[row, col] = math.comb(from_deg, col) * math.comb(delta, row - col) / denom
    return jnp.asarray(mat, dtype=jnp.float64)


@final
class RollingBallBlendParameterMap(AbstractBRepParameterMap):
    """Differentiable parameter map for Tier-2 rolling-ball, variable-radius,
    G2 quintic, curved chamfer, and N-sided setback corner B-Rep solids.

    Supports constant radius, variable-radius law parameters (linear, cubic Hermite,
    and B-spline control values), chamfer setbacks/angles, and corner setback scale
    under both ``jax.jacfwd`` (JVP) and ``jax.jacrev`` (VJP).
    """

    source: BRepModel
    reference: BRepModel
    edge_indices: tuple[int, ...] = eqx.field(static=True)
    edge_f_left: tuple[int, ...] = eqx.field(static=True)
    edge_f_right: tuple[int, ...] = eqx.field(static=True)
    edge_signs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_ribbon_faces: tuple[int, ...] = eqx.field(static=True)
    edge_ribbon_orients: tuple[int, ...] = eqx.field(static=True)
    edge_station_s: tuple[Array, ...]
    edge_station_q0: tuple[Array, ...]
    edge_v_knots: tuple[Array, ...]
    edge_trim_v: tuple[tuple[float, float], ...] = eqx.field(static=True)
    edge_quartic: tuple[bool, ...] = eqx.field(static=True)
    profile: BlendProfileMode = eqx.field(static=True)
    radius_laws: tuple[BlendRadiusLaw | None, ...]
    chamfer_d1: Array
    chamfer_d2: Array
    chamfer_angle: Array
    corner_strategy: CornerBlendStrategy = eqx.field(static=True)
    setback_scale: Array
    corner_vertices: tuple[int, ...] = eqx.field(static=True)
    corner_ccw_edges: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_ccw_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_edge_away: tuple[tuple[bool, ...], ...] = eqx.field(static=True)
    corner_patch_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    source_to_ref_face: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, spec: _RollingBallRealizationSpec, /) -> None:
        if not isinstance(spec, _RollingBallRealizationSpec):
            raise TypeError(
                "RollingBallBlendParameterMap requires a _RollingBallRealizationSpec."
            )
        if spec.corner_vertices and spec.corner_strategy == "analytic_sphere":
            raise ValueError(
                "RollingBallBlendParameterMap differentiable setback corners require "
                "setback_biquintic_g1 or setback_biquintic_g2 strategy."
            )
        self.source = spec.source
        self.reference = spec.reference
        self.edge_indices = spec.edge_indices
        self.edge_f_left = spec.edge_f_left
        self.edge_f_right = spec.edge_f_right
        self.edge_signs = spec.edge_signs
        self.edge_ribbon_faces = spec.edge_ribbon_faces
        self.edge_ribbon_orients = spec.edge_ribbon_orients
        self.edge_station_s = tuple(
            jnp.asarray(arr, dtype=jnp.float64) for arr in spec.edge_station_s
        )
        self.edge_station_q0 = tuple(
            jnp.asarray(arr, dtype=jnp.float64) for arr in spec.edge_station_q0
        )
        self.edge_v_knots = tuple(
            jnp.asarray(arr, dtype=jnp.float64) for arr in spec.edge_v_knots
        )
        self.edge_trim_v = spec.edge_trim_v
        self.edge_quartic = spec.edge_quartic
        self.profile = spec.profile
        self.radius_laws = spec.radius_laws
        self.chamfer_d1 = jnp.asarray(spec.chamfer_d1, dtype=jnp.float64)
        self.chamfer_d2 = jnp.asarray(spec.chamfer_d2, dtype=jnp.float64)
        self.chamfer_angle = jnp.asarray(spec.chamfer_angle, dtype=jnp.float64)
        self.corner_strategy = spec.corner_strategy
        self.setback_scale = jnp.asarray(spec.setback_scale, dtype=jnp.float64)
        self.corner_vertices = spec.corner_vertices
        self.corner_ccw_edges = spec.corner_ccw_edges
        self.corner_ccw_faces = spec.corner_ccw_faces
        self.corner_edge_away = spec.corner_edge_away
        self.corner_patch_faces = spec.corner_patch_faces
        self.source_to_ref_face = spec.source_to_ref_face

    def compile(
        self, context: _ParameterCollector, model: BRepModel, /
    ) -> _BoundRollingBallBlendParameterMap:
        if model.model_id != self.reference.model_id:
            raise ValueError(
                "RollingBallBlendParameterMap model must match its bound reference."
            )
        if (
            model.coordinate_contract.spatial_id
            != self.source.coordinate_contract.spatial_id
        ):
            raise ValueError(
                "RollingBallBlendParameterMap source and result coordinate contracts differ."
            )
        rev = self.source.source_revision
        src_g = self.source.geometry

        # Bind parameters cleanly by profile & radius law kind
        is_chamfer = self.profile in ("chamfer_two_distance", "chamfer_distance_angle")
        d1_bind: ParameterBinding | None = None
        d2_bind: ParameterBinding | None = None
        ang_bind: ParameterBinding | None = None
        edge_law_bindings: list[tuple[ParameterBinding, ...]] = []
        edge_law_kinds: list[str] = []

        if is_chamfer:
            d1_val = float(np.asarray(self.chamfer_d1, dtype=np.float64))
            d1_bind = context.bind(
                ParameterId(f"{rev}:chamfer", "chamfer_d1"),
                self.chamfer_d1,
                role="length",
                physical_scale=d1_val,
                bounds=(1.0e-6, 10.0 * d1_val),
            )
            if self.profile == "chamfer_two_distance":
                d2_val = float(np.asarray(self.chamfer_d2, dtype=np.float64))
                d2_bind = context.bind(
                    ParameterId(f"{rev}:chamfer", "chamfer_d2"),
                    self.chamfer_d2,
                    role="length",
                    physical_scale=d2_val,
                    bounds=(1.0e-6, 10.0 * d2_val),
                )
            else:
                ang_val = float(np.asarray(self.chamfer_angle, dtype=np.float64))
                ang_bind = context.bind(
                    ParameterId(f"{rev}:chamfer", "chamfer_angle"),
                    self.chamfer_angle,
                    role="angle",
                    physical_scale=ang_val,
                    bounds=(1.0e-4, 0.5 * math.pi - 1.0e-4),
                )
        else:
            for idx, (e_idx, law) in enumerate(
                zip(self.edge_indices, self.radius_laws, strict=True)
            ):
                if law is None:
                    raise ValueError("Fillet parameter map requires a BlendRadiusLaw.")
                edge_law_kinds.append(law.kind)
                ns = f"{rev}:edge:{e_idx}:fillet"
                match law.kind:
                    case "constant":
                        rv = float(np.asarray(law.r0, dtype=np.float64))
                        b0 = context.bind(
                            ParameterId(ns, "radius"),
                            law.r0,
                            role="length",
                            physical_scale=rv,
                            bounds=(1.0e-6, 10.0 * rv),
                        )
                        edge_law_bindings.append((b0,))
                    case "linear":
                        r0v = float(np.asarray(law.r0, dtype=np.float64))
                        r1v = float(np.asarray(law.r1, dtype=np.float64))
                        b0 = context.bind(
                            ParameterId(ns, "r0"),
                            law.r0,
                            role="length",
                            physical_scale=r0v,
                            bounds=(1.0e-6, 10.0 * max(r0v, r1v)),
                        )
                        b1 = context.bind(
                            ParameterId(ns, "r1"),
                            law.r1,
                            role="length",
                            physical_scale=r1v,
                            bounds=(1.0e-6, 10.0 * max(r0v, r1v)),
                        )
                        edge_law_bindings.append((b0, b1))
                    case "cubic_hermite":
                        r0v = float(np.asarray(law.r0, dtype=np.float64))
                        r1v = float(np.asarray(law.r1, dtype=np.float64))
                        scale_r = max(r0v, r1v)
                        b0 = context.bind(
                            ParameterId(ns, "r0"),
                            law.r0,
                            role="length",
                            physical_scale=scale_r,
                            bounds=(1.0e-6, 10.0 * scale_r),
                        )
                        b1 = context.bind(
                            ParameterId(ns, "r1"),
                            law.r1,
                            role="length",
                            physical_scale=scale_r,
                            bounds=(1.0e-6, 10.0 * scale_r),
                        )
                        bd0 = context.bind(
                            ParameterId(ns, "dr0"),
                            law.dr0,
                            role="length",
                            physical_scale=scale_r,
                        )
                        bd1 = context.bind(
                            ParameterId(ns, "dr1"),
                            law.dr1,
                            role="length",
                            physical_scale=scale_r,
                        )
                        edge_law_bindings.append((b0, b1, bd0, bd1))
                    case "bspline":
                        c_scale = float(
                            np.max(np.asarray(law.control_values, dtype=np.float64))
                        )
                        bc = context.bind(
                            ParameterId(ns, "control_values"),
                            law.control_values,
                            role="length",
                            physical_scale=c_scale,
                            bounds=(1.0e-6, 10.0 * c_scale),
                        )
                        edge_law_bindings.append((bc,))
                    case unreachable:
                        assert_never(unreachable)
                del idx

        setback_bind: ParameterBinding | None = None
        if self.corner_vertices:
            sb_v = float(np.asarray(self.setback_scale, dtype=np.float64))
            setback_bind = context.bind(
                ParameterId(f"{rev}:corner:setback", "setback_scale"),
                self.setback_scale,
                role="dimensionless",
                physical_scale=sb_v,
                bounds=(0.05, 5.0),
            )

        # Precompute guide curve jets, collocation inverses, Greville reparam matrices, and edge lengths!
        guide_p_list: list[Array] = []
        guide_dp_list: list[Array] = []
        guide_d2p_list: list[Array] = []
        orig_v_knots_list: list[Array] = []
        colloc_inv_list: list[Array] = []
        target_grev_list: list[Array] = []
        target_inv_list: list[Array] = []
        edge_lengths: list[float] = []
        u_flipped_list: list[bool] = []

        for idx, e_idx in enumerate(self.edge_indices):
            s_arr = np.asarray(self.edge_station_s[idx], dtype=np.float64)
            m = s_arr.shape[0]
            e_crv = src_g.curves[src_g.edge_curves[e_idx]]
            t0, t1 = (
                float(v) for v in np.asarray(src_g.edge_ranges[e_idx], dtype=np.float64)
            )
            dt = t1 - t0
            edge_lengths.append(_edge_arc_length(e_crv, t0, t1))

            def eval_c(
                s_val: Array, curve: BRepCurve = e_crv, a: float = t0, span: float = dt
            ) -> Array:
                return curve.evaluate(a + s_val * span)

            s_j = jnp.asarray(s_arr, dtype=jnp.float64)
            ep = jax.vmap(eval_c)(s_j)
            edp = jax.vmap(jax.jacfwd(eval_c))(s_j)
            ed2p = jax.vmap(jax.jacfwd(jax.jacfwd(eval_c)))(s_j)
            guide_p_list.append(ep)
            guide_dp_list.append(edp)
            guide_d2p_list.append(ed2p)

            # Original cubic B-spline knots matching cad_blend.cpp eq 9.8
            v_deg = 3
            orig_vk = np.zeros((m + v_deg + 1,), dtype=np.float64)
            for j in range(1, m - v_deg):
                orig_vk[j + v_deg] = float(np.mean(s_arr[j : j + v_deg]))
            orig_vk[m:] = 1.0
            mat_orig = np.stack(
                [_bspline_basis_row(orig_vk, v_deg, m, float(s)) for s in s_arr],
                axis=0,
            )
            orig_v_knots_list.append(jnp.asarray(orig_vk, dtype=jnp.float64))
            colloc_inv_list.append(
                jnp.asarray(np.linalg.inv(mat_orig), dtype=jnp.float64)
            )

            # Target ribbon v_knots (may differ from orig_vk if trimmed at corners!)
            ref_rib = model.patches[self.edge_ribbon_faces[idx]]
            if not isinstance(ref_rib, BSplineSurfacePatch):
                raise RuntimeError(
                    "Rolling-ball ribbon lost its BSplineSurfacePatch carrier."
                )
            tgt_vk = np.asarray(ref_rib.v_knots, dtype=np.float64)
            nv_tgt = ref_rib.control_points.shape[1]
            grev = np.asarray(
                [float(np.mean(tgt_vk[j + 1 : j + 1 + v_deg])) for j in range(nv_tgt)],
                dtype=np.float64,
            )
            grev[0] = 0.0
            grev[-1] = 1.0
            mat_tgt = np.stack(
                [_bspline_basis_row(tgt_vk, v_deg, nv_tgt, float(g_v)) for g_v in grev],
                axis=0,
            )
            target_grev_list.append(jnp.asarray(grev, dtype=jnp.float64))
            target_inv_list.append(jnp.asarray(np.linalg.inv(mat_tgt), dtype=jnp.float64))

            # Detect whether ribbon u was flipped in assembly by comparing u=0 point to surf1(q0[0, :2])
            p1_ref = np.asarray(
                self.source.patches[self.edge_f_left[idx]].evaluate(
                    self.edge_station_q0[idx][0, :2]
                ),
                dtype=np.float64,
            )
            p_rib_u0 = np.asarray(
                ref_rib.evaluate(jnp.asarray((0.0, 0.0), dtype=jnp.float64)),
                dtype=jnp.float64,
            )
            p_rib_u1 = np.asarray(
                ref_rib.evaluate(jnp.asarray((1.0, 0.0), dtype=jnp.float64)),
                dtype=jnp.float64,
            )
            # Only compare when untrimmed; when trimmed compare at v = 0.5!
            p1_mid = np.asarray(
                self.source.patches[self.edge_f_left[idx]].evaluate(
                    self.edge_station_q0[idx][m // 2, :2]
                ),
                dtype=np.float64,
            )
            p_rib_m0 = np.asarray(
                ref_rib.evaluate(jnp.asarray((0.0, 0.5), dtype=jnp.float64)),
                dtype=jnp.float64,
            )
            p_rib_m1 = np.asarray(
                ref_rib.evaluate(jnp.asarray((1.0, 0.5), dtype=jnp.float64)),
                dtype=jnp.float64,
            )
            del p1_ref, p_rib_u0, p_rib_u1
            u_flipped_list.append(
                float(np.linalg.norm(p_rib_m1 - p1_mid))
                < float(np.linalg.norm(p_rib_m0 - p1_mid))
            )

        # Precompute initial 2D rail intersection seeds (s1_0, s2_0) for every corner face!
        edge_to_slot = {e_idx: slot for slot, e_idx in enumerate(self.edge_indices)}
        corner_hit_seeds: list[Array] = []
        for c_i, v_idx in enumerate(self.corner_vertices):
            ccw_e = self.corner_ccw_edges[c_i]
            ccw_f = self.corner_ccw_faces[c_i]
            away_c = self.corner_edge_away[c_i]
            n_c = len(ccw_e)
            # Build untrimmed rail p-curves at reference stations
            rails_after: list[BSplineCurve] = []
            rails_before: list[BSplineCurve] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                q0_np = np.asarray(self.edge_station_q0[slot], dtype=np.float64)
                ainv = np.asarray(colloc_inv_list[slot], dtype=np.float64)
                vk = np.asarray(orig_v_knots_list[slot], dtype=np.float64)
                ones = np.ones((q0_np.shape[0],), dtype=np.float64)
                r1p = BSplineCurve(ainv @ q0_np[:, :2], ones, vk, 3)
                r2p = BSplineCurve(ainv @ q0_np[:, 2:], ones, vk, 3)
                f_after = ccw_f[k]
                f_before = ccw_f[(k - 1) % n_c]
                if (
                    self.edge_f_left[slot] == f_after
                    and self.edge_f_right[slot] == f_before
                ):
                    pa, pb = r1p, r2p
                else:
                    pa, pb = r2p, r1p
                if not away_c[k]:
                    pa = _reverse_bspline_curve(pa)
                    pb = _reverse_bspline_curve(pb)
                rails_after.append(pa)
                rails_before.append(pb)
            seeds_c = np.zeros((n_c, 2), dtype=np.float64)
            for k in range(n_c):
                kp1 = (k + 1) % n_c
                hit = _intersect_2d_bsplines(rails_after[k], rails_before[kp1], 0.2, 0.2)
                if hit is None:
                    raise ValueError(
                        f"Failed to seed corner rail intersection at vertex {v_idx}."
                    )
                seeds_c[k, 0] = hit[0]
                seeds_c[k, 1] = hit[1]
            corner_hit_seeds.append(jnp.asarray(seeds_c, dtype=jnp.float64))

        return _BoundRollingBallBlendParameterMap(
            source=self.source,
            model=model,
            profile=self.profile,
            corner_strategy=self.corner_strategy,
            edge_indices=self.edge_indices,
            edge_f_left=self.edge_f_left,
            edge_f_right=self.edge_f_right,
            edge_signs=self.edge_signs,
            edge_ribbon_faces=self.edge_ribbon_faces,
            edge_quartic=self.edge_quartic,
            edge_u_flipped=tuple(u_flipped_list),
            edge_lengths=tuple(edge_lengths),
            edge_law_kinds=tuple(edge_law_kinds),
            edge_law_bindings=tuple(edge_law_bindings),
            edge_bspline_degrees=tuple(
                3 if law is None else law.degree for law in self.radius_laws
            ),
            edge_bspline_knots=tuple(
                () if law is None else law.knots for law in self.radius_laws
            ),
            d1_binding=d1_bind,
            d2_binding=d2_bind,
            angle_binding=ang_bind,
            setback_binding=setback_bind,
            edge_station_s=self.edge_station_s,
            edge_station_q0=self.edge_station_q0,
            guide_p=tuple(guide_p_list),
            guide_dp=tuple(guide_dp_list),
            guide_d2p=tuple(guide_d2p_list),
            orig_v_knots=tuple(orig_v_knots_list),
            colloc_inv=tuple(colloc_inv_list),
            target_greville=tuple(target_grev_list),
            target_mat_inv=tuple(target_inv_list),
            corner_vertices=self.corner_vertices,
            corner_ccw_edges=self.corner_ccw_edges,
            corner_ccw_faces=self.corner_ccw_faces,
            corner_edge_away=self.corner_edge_away,
            corner_patch_faces=self.corner_patch_faces,
            corner_hit_seeds=tuple(corner_hit_seeds),
        )


@final
class _BoundRollingBallBlendParameterMap(AbstractBoundBRepParameterMap):
    source: BRepModel
    model: BRepModel
    profile: BlendProfileMode = eqx.field(static=True)
    corner_strategy: CornerBlendStrategy = eqx.field(static=True)
    edge_indices: tuple[int, ...] = eqx.field(static=True)
    edge_f_left: tuple[int, ...] = eqx.field(static=True)
    edge_f_right: tuple[int, ...] = eqx.field(static=True)
    edge_signs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_ribbon_faces: tuple[int, ...] = eqx.field(static=True)
    edge_quartic: tuple[bool, ...] = eqx.field(static=True)
    edge_u_flipped: tuple[bool, ...] = eqx.field(static=True)
    edge_lengths: tuple[float, ...] = eqx.field(static=True)
    edge_law_kinds: tuple[str, ...] = eqx.field(static=True)
    edge_law_bindings: tuple[tuple[ParameterBinding, ...], ...] = eqx.field(static=True)
    edge_bspline_degrees: tuple[int, ...] = eqx.field(static=True)
    edge_bspline_knots: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    d1_binding: ParameterBinding | None = eqx.field(static=True)
    d2_binding: ParameterBinding | None = eqx.field(static=True)
    angle_binding: ParameterBinding | None = eqx.field(static=True)
    setback_binding: ParameterBinding | None = eqx.field(static=True)
    edge_station_s: tuple[Array, ...]
    edge_station_q0: tuple[Array, ...]
    guide_p: tuple[Array, ...]
    guide_dp: tuple[Array, ...]
    guide_d2p: tuple[Array, ...]
    orig_v_knots: tuple[Array, ...]
    colloc_inv: tuple[Array, ...]
    target_greville: tuple[Array, ...]
    target_mat_inv: tuple[Array, ...]
    corner_vertices: tuple[int, ...] = eqx.field(static=True)
    corner_ccw_edges: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_ccw_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_edge_away: tuple[tuple[bool, ...], ...] = eqx.field(static=True)
    corner_patch_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_hit_seeds: tuple[Array, ...]

    def _read_law(self, slot: int, state: DesignState, /) -> BlendRadiusLaw:
        kind = self.edge_law_kinds[slot]
        binds = self.edge_law_bindings[slot]
        if kind == "constant":
            return BlendRadiusLaw.constant(binds[0].read(state))
        if kind == "linear":
            return BlendRadiusLaw.linear(binds[0].read(state), binds[1].read(state))
        if kind == "cubic_hermite":
            return BlendRadiusLaw.cubic_hermite(
                binds[0].read(state),
                binds[1].read(state),
                binds[2].read(state),
                binds[3].read(state),
            )
        return BlendRadiusLaw.bspline(
            self.edge_bspline_degrees[slot],
            self.edge_bspline_knots[slot],
            binds[0].read(state),
        )

    def realize(self, state: DesignState, /) -> BRepParameterGeometry:
        is_chamfer = self.profile in ("chamfer_two_distance", "chamfer_distance_angle")
        d1_val: Array | None = None
        d2_val: Array | None = None
        if is_chamfer:
            if self.d1_binding is None:
                raise RuntimeError("Chamfer parameter map missing d1 binding.")
            d1_val = self.d1_binding.read(state)
            if self.profile == "chamfer_two_distance":
                if self.d2_binding is None:
                    raise RuntimeError("Two-distance chamfer map missing d2 binding.")
                d2_val = self.d2_binding.read(state)
            else:
                if self.angle_binding is None:
                    raise RuntimeError(
                        "Distance-angle chamfer map missing angle binding."
                    )
                d2_val = d1_val * jnp.tan(self.angle_binding.read(state))

        # Step 1: Solve every blended edge's untrimmed ribbon & rail p-curves in pure JAX!
        untrimmed_ctrl: list[Array] = []
        untrimmed_w: list[Array] = []
        untrimmed_r1_uv: list[Array] = []
        untrimmed_r2_uv: list[Array] = []
        laws_read: list[BlendRadiusLaw | None] = []

        for slot in range(len(self.edge_indices)):
            surf1 = self.source.patches[self.edge_f_left[slot]]
            surf2 = self.source.patches[self.edge_f_right[slot]]
            s1, s2 = float(self.edge_signs[slot][0]), float(self.edge_signs[slot][1])
            s_arr = self.edge_station_s[slot]
            q0_arr = self.edge_station_q0[slot]
            ep = self.guide_p[slot]
            edp = self.guide_dp[slot]
            ed2p = self.guide_d2p[slot]

            if is_chamfer and d1_val is not None and d2_val is not None:
                laws_read.append(None)
                uv1_s, uv2_s, cross_pts, cross_w = jax.vmap(
                    lambda p_e, dp_e, q_e: _jax_solve_chamfer_station(
                        surf1, surf2, d1_val, d2_val, p_e, dp_e, q_e
                    )
                )(ep, edp, q0_arr)
            else:
                law = self._read_law(slot, state)
                laws_read.append(law)
                r_s = law.evaluate(s_arr)
                dr_s = law.derivative(s_arr)
                quartic_flag = self.edge_quartic[slot]
                uv1_s, uv2_s, cross_pts, cross_w = jax.vmap(
                    lambda rv, drv, p_e, dp_e, d2p_e, q_e: _jax_solve_rb_station(
                        surf1,
                        surf2,
                        s1,
                        s2,
                        self.profile,
                        quartic_flag,
                        rv,
                        drv,
                        p_e,
                        dp_e,
                        d2p_e,
                        q_e,
                    )
                )(r_s, dr_s, ep, edp, ed2p, q0_arr)

            # Loft along v using prefactored collocation inverse A_inv!
            a_inv = self.colloc_inv[slot]
            # cross_pts: (m, nu, 3), cross_w: (m, nu)
            w_ctrl = contract("ij,ju->ui", a_inv, cross_w)  # (nu, m)
            hw_ctrl = contract("ij,juc->uic", a_inv, cross_pts * cross_w[:, :, None])
            ctrl = hw_ctrl / w_ctrl[:, :, None]  # (nu, m, 3)
            r1_uv_c = a_inv @ uv1_s  # (m, 2)
            r2_uv_c = a_inv @ uv2_s  # (m, 2)
            untrimmed_ctrl.append(ctrl)
            untrimmed_w.append(w_ctrl)
            untrimmed_r1_uv.append(r1_uv_c)
            untrimmed_r2_uv.append(r2_uv_c)

        # Step 2: Compute differentiable setback corners & corner cap patches!
        patches = list(self.model.patches)
        edge_to_slot = {e_idx: slot for slot, e_idx in enumerate(self.edge_indices)}
        s_trim_lo = [jnp.asarray(0.0, dtype=jnp.float64) for _ in self.edge_indices]
        s_trim_hi = [jnp.asarray(1.0, dtype=jnp.float64) for _ in self.edge_indices]
        sb_scale = (
            self.setback_binding.read(state)
            if self.setback_binding is not None
            else jnp.asarray(1.0, dtype=jnp.float64)
        )
        corner_set = frozenset(self.corner_vertices)
        src_orient = np.asarray(self.source.orientation, dtype=np.float64)

        for c_i, v_idx in enumerate(self.corner_vertices):
            ccw_e = self.corner_ccw_edges[c_i]
            ccw_f = self.corner_ccw_faces[c_i]
            away_c = self.corner_edge_away[c_i]
            n_c = len(ccw_e)
            seeds_c = self.corner_hit_seeds[c_i]

            # Build oriented 2D rail controls & knots around corner vertex v_idx
            rails_after: list[tuple[Array, Array]] = []
            rails_before: list[tuple[Array, Array]] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                vk = self.orig_v_knots[slot]
                f_after = ccw_f[k]
                f_before = ccw_f[(k - 1) % n_c]
                if (
                    self.edge_f_left[slot] == f_after
                    and self.edge_f_right[slot] == f_before
                ):
                    ca, cb = untrimmed_r1_uv[slot], untrimmed_r2_uv[slot]
                else:
                    ca, cb = untrimmed_r2_uv[slot], untrimmed_r1_uv[slot]
                if not away_c[k]:
                    ca = ca[::-1]
                    cb = cb[::-1]
                    vk_use = 1.0 - vk[::-1]
                else:
                    vk_use = vk
                rails_after.append((ca, vk_use))
                rails_before.append((cb, vk_use))

            # Intersect rails on each face F_k with 3 pure-JAX Newton steps!
            s_left_hit: list[Array] = [jnp.asarray(0.0, dtype=jnp.float64)] * n_c
            s_right_hit: list[Array] = [jnp.asarray(0.0, dtype=jnp.float64)] * n_c
            q_uvs: list[Array] = []
            for k in range(n_c):
                kp1 = (k + 1) % n_c
                s_kr, s_kp1l, uv_q = _jax_intersect_2d_bsplines(
                    rails_after[k][0],
                    rails_after[k][1],
                    3,
                    rails_before[kp1][0],
                    rails_before[kp1][1],
                    3,
                    seeds_c[k, 0],
                    seeds_c[k, 1],
                )
                s_right_hit[k] = s_kr
                s_left_hit[kp1] = s_kp1l
                q_uvs.append(uv_q)

            # Smooth setback parameter s_k* matching _build_corner_cap_for_vertex!
            s_stars: list[Array] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                sl, sr = s_left_hit[k], s_right_hit[k]
                s_min = jnp.where(sl > sr, sl, jnp.where(sr > sl, sr, 0.5 * (sl + sr)))
                v0_e, v1_e = self.source.geometry.edge_vertices[e_idx]
                far_v = v1_e if away_c[k] else v0_e
                s_max = 0.45 if far_v in corner_set else 0.78
                law_k = laws_read[slot]
                if law_k is not None:
                    r_loc = law_k.evaluate(
                        jnp.asarray(0.0 if away_c[k] else 1.0, dtype=jnp.float64)
                    )
                elif d1_val is not None and d2_val is not None:
                    r_loc = jnp.maximum(d1_val, d2_val)
                else:
                    r_loc = jnp.asarray(0.1, dtype=jnp.float64)
                margin = sb_scale * (0.45 * r_loc / max(1.0e-12, self.edge_lengths[slot]))
                margin = jnp.minimum(margin, 0.55 * (s_max - s_min))
                s_star = s_min + margin
                s_stars.append(s_star)
                if away_c[k]:
                    s_trim_lo[slot] = s_star
                else:
                    s_trim_hi[slot] = 1.0 - s_star

            # Build 2N boundary curves & cross-derivatives in pure JAX!
            raw_b: list[Array] = []
            raw_t: list[Array] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                v_eval = s_stars[k] if away_c[k] else (1.0 - s_stars[k])
                v_dir = 1.0 if away_c[k] else -1.0
                c_u, dc_dv = _jax_eval_ribbon_at_v(
                    untrimmed_ctrl[slot],
                    untrimmed_w[slot],
                    self.orig_v_knots[slot],
                    3,
                    v_eval,
                )
                dc_dv = v_dir * dc_dv
                f_before = ccw_f[(k - 1) % n_c]
                if self.edge_f_left[slot] != f_before:
                    c_u = c_u[::-1]
                    dc_dv = dc_dv[::-1]
                if dc_dv.shape[0] - 1 > 4:
                    # Project deg 5 -> deg 3 matching _build_corner_cap_for_vertex
                    ts6 = np.linspace(0.0, 1.0, 6, dtype=np.float64)
                    b5 = jnp.asarray(
                        [
                            [
                                math.comb(5, i)
                                * (float(t) ** i)
                                * ((1.0 - float(t)) ** (5 - i))
                                for i in range(6)
                            ]
                            for t in ts6
                        ],
                        dtype=jnp.float64,
                    )
                    b3 = jnp.asarray(
                        [
                            [
                                math.comb(3, i)
                                * (float(t) ** i)
                                * ((1.0 - float(t)) ** (3 - i))
                                for i in range(4)
                            ]
                            for t in ts6
                        ],
                        dtype=jnp.float64,
                    )
                    vals = b5 @ dc_dv
                    rhs = vals - (b3[:, 0:1] * dc_dv[0] + b3[:, 3:4] * dc_dv[-1])
                    b_mid = b3[:, 1:3]
                    mid_sol = jnp.linalg.solve(b_mid.T @ b_mid, b_mid.T @ rhs)
                    dc_dv = jnp.stack(
                        (dc_dv[0], mid_sol[0], mid_sol[1], dc_dv[-1]), axis=0
                    )
                raw_b.append(c_u)
                raw_t.append(dc_dv)

                # Setback curve G_k on face F_k
                kp1 = (k + 1) % n_c
                uv_b, duv_b = _jax_eval_bspline_curve_and_deriv(
                    rails_after[k][0], rails_after[k][1], 3, s_stars[k]
                )
                uv_a, duv_a = _jax_eval_bspline_curve_and_deriv(
                    rails_before[kp1][0], rails_before[kp1][1], 3, s_stars[kp1]
                )
                t_start_uv = -duv_b
                t_end_uv = duv_a
                det_t = t_start_uv[0] * t_end_uv[1] - t_start_uv[1] * t_end_uv[0]
                rhs_t = uv_a - uv_b
                a_s = (rhs_t[0] * t_end_uv[1] - rhs_t[1] * t_end_uv[0]) / jnp.where(
                    jnp.abs(det_t) > 1.0e-12, det_t, 1.0
                )
                uv_c = jnp.where(
                    jnp.abs(det_t) > 1.0e-12, uv_b + a_s * t_start_uv, q_uvs[k]
                )
                alpha_b = 2.0 / 3.0
                uv_ctrl = jnp.stack(
                    (
                        uv_b,
                        (1.0 - alpha_b) * uv_b + alpha_b * uv_c,
                        (1.0 - alpha_b) * uv_a + alpha_b * uv_c,
                        uv_a,
                    ),
                    axis=0,
                )
                face_patch = self.source.patches[ccw_f[k]]
                f_or = float(src_orient[ccw_f[k]])
                if isinstance(face_patch, PlanePatch):
                    g_ctrl = (
                        face_patch.origin[None, :]
                        + uv_ctrl[:, 0:1] * face_patch.first_axis[None, :]
                        + uv_ctrl[:, 1:2] * face_patch.second_axis[None, :]
                    )
                    n_raw = jnp.cross(face_patch.first_axis, face_patch.second_axis)
                    n_out = f_or * n_raw / jnp.linalg.norm(n_raw)
                    dg_ctrl = 3.0 * (g_ctrl[1:] - g_ctrl[:-1])
                    tg_ctrl = jnp.cross(dg_ctrl, n_out[None, :])
                else:
                    p0, du0, dv0, _ = _jax_surface_differential(face_patch, uv_ctrl[0])[
                        :3
                    ] + (None,)
                    p3, du3, dv3, _ = _jax_surface_differential(face_patch, uv_ctrl[3])[
                        :3
                    ] + (None,)
                    duv0 = 3.0 * (uv_ctrl[1] - uv_ctrl[0])
                    duv3 = 3.0 * (uv_ctrl[3] - uv_ctrl[2])
                    dp0 = duv0[0] * du0 + duv0[1] * dv0
                    dp3 = duv3[0] * du3 + duv3[1] * dv3
                    g_ctrl = jnp.stack((p0, p0 + dp0 / 3.0, p3 - dp3 / 3.0, p3), axis=0)
                    ts4 = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
                    b3_m = jnp.asarray(
                        [
                            [
                                math.comb(3, i)
                                * (float(t) ** i)
                                * ((1.0 - float(t)) ** (3 - i))
                                for i in range(4)
                            ]
                            for t in ts4
                        ],
                        dtype=jnp.float64,
                    )
                    b2_m = jnp.asarray(
                        [
                            [
                                math.comb(2, i)
                                * (float(t) ** i)
                                * ((1.0 - float(t)) ** (2 - i))
                                for i in range(3)
                            ]
                            for t in ts4
                        ],
                        dtype=jnp.float64,
                    )
                    dg_ctrl = 3.0 * (g_ctrl[1:] - g_ctrl[:-1])
                    uv_samp = b3_m @ uv_ctrl
                    t_samp = b2_m @ dg_ctrl
                    n_samp = jax.vmap(
                        lambda uv_pt: (
                            f_or * _jax_surface_differential(face_patch, uv_pt)[6]
                        )
                    )(uv_samp)
                    tg_ctrl = jnp.linalg.solve(b3_m, jnp.cross(t_samp, n_samp))
                raw_b.append(g_ctrl)
                raw_t.append(tg_ctrl)

            # Pin closure endpoints identically
            for k in range(n_c):
                c_idx = 2 * k
                g_idx = 2 * k + 1
                next_c = (2 * (k + 1)) % (2 * n_c)
                raw_b[g_idx] = (
                    raw_b[g_idx].at[0].set(raw_b[c_idx][-1]).at[-1].set(raw_b[next_c][0])
                )

            max_b_deg = max(b.shape[0] - 1 for b in raw_b)
            max_t_deg = max(t.shape[0] - 1 for t in raw_t)
            b_arr = jnp.stack(
                [_bernstein_elevation_jax(b.shape[0] - 1, max_b_deg) @ b for b in raw_b],
                axis=0,
            )
            t_arr = jnp.stack(
                [_bernstein_elevation_jax(t.shape[0] - 1, max_t_deg) @ t for t in raw_t],
                axis=0,
            )
            cont: ExtraordinaryCornerContinuity = (
                "G2" if self.corner_strategy == "setback_biquintic_g2" else "G1"
            )
            cap_res = synthesize_extraordinary_corner_cap(b_arr, t_arr, continuity=cont)
            cap_knots = jnp.asarray((0.0,) * 6 + (1.0,) * 6, dtype=jnp.float64)
            cap_w = jnp.ones((6, 6), dtype=jnp.float64)
            for s_idx, f_ref in enumerate(self.corner_patch_faces[c_i]):
                patches[f_ref] = _RealizedBSplineSurfacePatch(
                    cap_res.coefficients[s_idx],
                    cap_w,
                    cap_knots,
                    cap_knots,
                    5,
                    5,
                    parameter_domain=((0.0, 1.0), (0.0, 1.0)),
                )

        # Step 3: Realize all ribbon BSplineSurfacePatches (trimmed on [s_trim_lo, s_trim_hi])!
        for slot in range(len(self.edge_indices)):
            f_rib = self.edge_ribbon_faces[slot]
            ref_rib = self.model.patches[f_rib]
            if not isinstance(ref_rib, BSplineSurfacePatch):
                raise RuntimeError("Ribbon face lost its BSplineSurfacePatch carrier.")
            if (
                self.corner_vertices
                or untrimmed_ctrl[slot].shape[1] != ref_rib.control_points.shape[1]
            ):
                rib_ctrl, rib_w = _jax_reparam_ribbon_v(
                    untrimmed_ctrl[slot],
                    untrimmed_w[slot],
                    self.orig_v_knots[slot],
                    3,
                    s_trim_lo[slot],
                    s_trim_hi[slot],
                    self.target_greville[slot],
                    self.target_mat_inv[slot],
                )
            else:
                rib_ctrl = untrimmed_ctrl[slot]
                rib_w = untrimmed_w[slot]
            if self.edge_u_flipped[slot]:
                rib_ctrl = rib_ctrl[::-1]
                rib_w = rib_w[::-1]
            patches[f_rib] = _RealizedBSplineSurfacePatch(
                rib_ctrl,
                rib_w,
                ref_rib.u_knots,
                ref_rib.v_knots,
                ref_rib.u_degree,
                ref_rib.v_degree,
                parameter_domain=ref_rib.parameter_domain,
            )

        # Step 4: Realize vertices, curves, and p-curves coherently from realized patches!
        orig_g = self.model.geometry
        vertex_pts = orig_g.vertex_points
        curves = list(orig_g.curves)
        pcurves = list(orig_g.pcurves)
        # Update vertex positions and edge curves owned by realized BSplineSurfacePatch faces!
        # Walk every edge: if either incident face is a realized _RealizedBSplineSurfacePatch
        # with an affine boundary p-curve, evaluate its exact 3D curve & endpoints!
        face_coedges: dict[int, list[tuple[int, int]]] = {}
        for f_i, loops in enumerate(orig_g.face_loops):
            for loop in loops:
                for ce in loop:
                    face_coedges.setdefault(orig_g.coedge_edges[ce], []).append((f_i, ce))

        updated_verts: dict[int, Array] = {}
        for e_i, c_idx in enumerate(orig_g.edge_curves):
            if c_idx < 0:
                continue
            owners = face_coedges.get(e_i, [])
            realized_owner = next(
                (
                    (f_i, ce)
                    for f_i, ce in owners
                    if isinstance(patches[f_i], _RealizedBSplineSurfacePatch)
                ),
                None,
            )
            if realized_owner is None:
                continue
            f_owner, ce_owner = realized_owner
            rpatch = patches[f_owner]
            if not isinstance(rpatch, _RealizedBSplineSurfacePatch):
                continue
            pc_owner = orig_g.pcurves[ce_owner]
            t0, t1 = orig_g.edge_ranges[e_i, 0], orig_g.edge_ranges[e_i, 1]
            uv_start = pc_owner.evaluate(t0)
            uv_end = pc_owner.evaluate(t1)
            v0, v1 = orig_g.edge_vertices[e_i]
            updated_verts[v0] = rpatch.evaluate(uv_start)
            updated_verts[v1] = rpatch.evaluate(uv_end)
            src_c = orig_g.curves[c_idx]
            if isinstance(src_c, BSplineCurve):
                n_c = src_c.control_points.shape[0]
                deg_c = src_c.degree
                kn_c = src_c.knots
                # Sample at Greville abscissae along p-curve on rpatch and refit 3D curve!
                kn_np = np.asarray(kn_c, dtype=np.float64)
                grev_c = np.asarray(
                    [float(np.mean(kn_np[j + 1 : j + 1 + deg_c])) for j in range(n_c)],
                    dtype=np.float64,
                )
                grev_c[0] = float(kn_np[deg_c])
                grev_c[-1] = float(kn_np[n_c])
                m_c = np.stack(
                    [_bspline_basis_row(kn_np, deg_c, n_c, float(gv)) for gv in grev_c],
                    axis=0,
                )
                m_c_inv = jnp.asarray(np.linalg.inv(m_c), dtype=jnp.float64)
                uv_eval = jax.vmap(pc_owner.evaluate)(
                    jnp.asarray(grev_c, dtype=jnp.float64)
                )
                pts_eval = rpatch.evaluate(uv_eval)
                # Preserve weights if rational, else unit weights
                w_c = src_c.weights
                w_at_g = jnp.asarray(m_c, dtype=jnp.float64) @ w_c
                new_c_ctrl = (m_c_inv @ (pts_eval * w_at_g[:, None])) / w_c[:, None]
                curves[c_idx] = _RealizedBSplineCurve(
                    new_c_ctrl,
                    w_c,
                    kn_c,
                    deg_c,
                    parameter_domain=src_c.parameter_domain,
                )

        if updated_verts:
            idx_arr = jnp.asarray(tuple(updated_verts.keys()), dtype=jnp.int32)
            val_arr = jnp.stack(tuple(updated_verts.values()), axis=0)
            vertex_pts = vertex_pts.at[idx_arr].set(val_arr)

        # Update line curves whose endpoints moved, and planar face p-curves!
        for e_i, c_idx in enumerate(orig_g.edge_curves):
            if c_idx < 0:
                continue
            v0, v1 = orig_g.edge_vertices[e_i]
            if v0 not in updated_verts and v1 not in updated_verts:
                continue
            if isinstance(curves[c_idx], (LineCurve, ExactLineCurve)):
                t0_f = float(np.asarray(orig_g.edge_ranges[e_i, 0], dtype=np.float64))
                t1_f = float(np.asarray(orig_g.edge_ranges[e_i, 1], dtype=np.float64))
                p0, p1 = vertex_pts[v0], vertex_pts[v1]
                slope = (p1 - p0) / (t1_f - t0_f)
                orig_p = p0 - t0_f * slope
                curves[c_idx] = _RealizedLineCurve(
                    orig_p, slope, parameter_domain=(t0_f, t1_f)
                )

        # Update p-curves on PlanePatch faces to track realized 3D edge curves!
        for f_i, patch in enumerate(patches):
            if not isinstance(patch, PlanePatch):
                continue
            for loop in orig_g.face_loops[f_i]:
                for ce in loop:
                    e_i = orig_g.coedge_edges[ce]
                    c_idx = orig_g.edge_curves[e_i]
                    if c_idx < 0:
                        continue
                    cur_c = curves[c_idx]
                    if isinstance(cur_c, _RealizedLineCurve):
                        u0 = _plane_uv_jax(patch, cur_c.origin)
                        u1 = _plane_uv_jax(patch, cur_c.origin + cur_c.direction)
                        pcurves[ce] = _RealizedLineCurve(
                            u0, u1 - u0, parameter_domain=cur_c.parameter_domain
                        )
                    elif isinstance(cur_c, _RealizedBSplineCurve):
                        uv_ctrl = jax.vmap(lambda pt: _plane_uv_jax(patch, pt))(
                            cur_c.control_points
                        )
                        pcurves[ce] = _RealizedBSplineCurve(
                            uv_ctrl,
                            cur_c.weights,
                            cur_c.knots,
                            cur_c.degree,
                            parameter_domain=cur_c.parameter_domain,
                        )

        return BRepParameterGeometry(
            patches=tuple(patches),
            source_geometry=orig_g,
            parameter_bounds=self.model.parameter_bounds,
            orientation=self.model.orientation,
            trim_domains=self.model.trim_domains,
            triangle_parameters=None,
            source_patches=self.model.patches,
            vertex_points=vertex_pts,
            curves=tuple(curves),
            pcurves=tuple(pcurves),
            edge_ranges=orig_g.edge_ranges,
        )
