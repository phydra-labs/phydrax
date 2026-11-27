#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Differentiable fixed-topology parameter maps for analytic and rolling-ball blends."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._custom_root import custom_root
from ..._strict import StrictModule
from ...ein import contract
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    LinearDerivativeSolvePolicy,
    PreparedFactorization,
    RHSLayout,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...nonlinear import LocalRootPlan, VectorLocalRootPlan
from .._bernstein_interval import bernstein_elevation_matrix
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
from ._bspline_ops import bspline_basis_matrix, greville_abscissae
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
    AbstractCurve,
    AbstractSurfacePatch,
    BRepCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)
from ._planar_blend import planar_blend_parameter_range
from ._rolling_ball import (
    _CoonsFaceSpec,
    _edge_arc_length,
    _intersect_2d_bsplines,
    _project_point_to_patch,
    _reverse_bspline_curve,
    _RollingBallRealizationSpec,
    _smooth_max_jax,
    _smooth_min_jax,
    BlendProfileMode,
    BlendRadiusLaw,
    CornerBlendStrategy,
)


_SMALL_PLAN_2 = SmallLinearSolvePlan(2)
_SMALL_PLAN_3 = SmallLinearSolvePlan(3)
_SMALL_PLAN_4 = SmallLinearSolvePlan(4)
_SMALL_PLANS: dict[int, SmallLinearSolvePlan] = {
    2: _SMALL_PLAN_2,
    3: _SMALL_PLAN_3,
    4: _SMALL_PLAN_4,
}
_SCALAR_ROOT_CURVE_PROJ = LocalRootPlan(
    maximum_steps=10,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="brep-fillet-curve-projection",
)
_SCALAR_ROOT_QUINTIC_ARC = LocalRootPlan(
    maximum_steps=12,
    tolerance=1.0e-13,
    minimum_derivative=1.0e-14,
    plan_id="brep-fillet-quintic-conic-arc",
)
_SCALAR_ROOT_CLOSEST_RQ = LocalRootPlan(
    maximum_steps=8,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="brep-fillet-quartic-closest-rq",
)
_SCALAR_ROOT_PLANE_TRIM = LocalRootPlan(
    maximum_steps=10,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="brep-fillet-end-plane-trim",
)
_SCALAR_ROOT_CONIC_SLICE = LocalRootPlan(
    maximum_steps=10,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="brep-fillet-conic-slice-mid",
)
_VEC2_ROOT_CHAMFER = VectorLocalRootPlan(
    2,
    maximum_steps=8,
    tolerance=1.0e-12,
    plan_id="brep-fillet-chamfer-station",
)
_VEC2_ROOT_RAIL_INTERSECT = VectorLocalRootPlan(
    2,
    maximum_steps=8,
    tolerance=1.0e-12,
    plan_id="brep-fillet-2d-rail-intersect",
)


def _factor_dense_lu(mat: np.ndarray | Array, /) -> PreparedFactorization:
    """Factor a static square matrix once via ``phydrax.linalg.factorize``."""
    return factorize(
        DenseLinearOperator(jnp.asarray(mat, dtype=jnp.float64)),
        FactorizationPolicy(
            "lu",
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        ),
    )


def _solve_factored_rhs(fac: PreparedFactorization, rhs: Array, /) -> Array:
    """Solve ``A X = rhs`` against a prepared LU factorization for arbitrary trailing axes."""
    if rhs.ndim == 1:
        return fac.solve(rhs).value
    n_rows = rhs.shape[0]
    tail = rhs.shape[1:]
    n_cols = math.prod(tail)
    sol = fac.solve(rhs.reshape((n_rows, n_cols)), rhs_layout=RHSLayout((n_cols,))).value
    return sol.reshape((n_rows, *tail))


def _solve_small_root_ift(
    dimension: int,
    residual: Callable[[Array], Array],
    initial: Array,
    primal_solve: Callable[[Callable[[Array], Array], Array], Array],
    /,
) -> Array:
    """Solve a small vector root with exact implicit-function differentiation."""
    plan = _SMALL_PLANS[dimension]

    def tangent_solve(
        linearize: Callable[[Array], Array], right_hand_side: Array
    ) -> Array:
        basis = jnp.eye(dimension, dtype=right_hand_side.dtype)
        matrix = jax.vmap(linearize)(basis).T

        def solve_linear(op: Array, right: Array) -> Array:
            res = solve_small_linear(plan, op, right)
            return jnp.where(res.successful, res.value, jnp.full_like(right, jnp.nan))

        return jax.lax.custom_linear_solve(
            linearize,
            right_hand_side,
            solve=lambda _, right: solve_linear(matrix, right),
            transpose_solve=lambda _, right: solve_linear(matrix.T, right),
        )

    return custom_root(residual, initial, primal_solve, tangent_solve)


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


def _safe_norm(vec: Array, /) -> Array:
    return jnp.sqrt(jnp.maximum(jnp.sum(vec * vec, axis=-1), 1.0e-30))


def _jax_surface_val_and_partials(
    patch: AbstractSurfacePatch, uv: Array, /
) -> tuple[Array, Array, Array]:
    """Pure-JAX ``(pt, su, sv)`` with analytic fast paths avoiding nested AD."""
    u, v = uv[0], uv[1]
    if isinstance(patch, PlanePatch):
        e1, e2 = patch.first_axis, patch.second_axis
        return patch.origin + u * e1 + v * e2, e1, e2
    if isinstance(patch, CylinderPatch):
        e1, e2, ax, r = (
            patch.first_axis,
            patch.second_axis,
            patch.axis,
            patch.radius,
        )
        c, s = jnp.cos(u), jnp.sin(u)
        pt = patch.origin + r * (c * e1 + s * e2) + v * ax
        return pt, r * (-s * e1 + c * e2), ax
    if isinstance(patch, ConePatch):
        e1, e2, ax = patch.first_axis, patch.second_axis, patch.axis
        tan_a = jnp.tan(patch.semi_angle)
        rad = patch.reference_radius + v * tan_a
        c, s = jnp.cos(u), jnp.sin(u)
        radial = c * e1 + s * e2
        pt = patch.origin + v * ax + rad * radial
        return pt, rad * (-s * e1 + c * e2), ax + tan_a * radial
    if isinstance(patch, SpherePatch):
        e1, e2, ax, r = (
            patch.first_axis,
            patch.second_axis,
            patch.axis,
            patch.radius,
        )
        cu, su_v = jnp.cos(u), jnp.sin(u)
        cv, sv_v = jnp.cos(v), jnp.sin(v)
        eq = cu * e1 + su_v * e2
        eq_u = -su_v * e1 + cu * e2
        pt = patch.center + r * (cv * eq + sv_v * ax)
        return pt, (r * cv) * eq_u, r * (-sv_v * eq + cv * ax)
    if isinstance(patch, TorusPatch):
        e1, e2, ax = patch.first_axis, patch.second_axis, patch.axis
        rmaj, rmin = patch.major_radius, patch.minor_radius
        cu, su_v = jnp.cos(u), jnp.sin(u)
        cv, sv_v = jnp.cos(v), jnp.sin(v)
        radial = cu * e1 + su_v * e2
        radial_u = -su_v * e1 + cu * e2
        rho = rmaj + rmin * cv
        pt = patch.center + rho * radial + (rmin * sv_v) * ax
        return pt, rho * radial_u, rmin * (-sv_v * radial + cv * ax)
    e0 = jnp.asarray((1.0, 0.0), dtype=jnp.float64)
    e1_b = jnp.asarray((0.0, 1.0), dtype=jnp.float64)
    pt, lin = jax.linearize(patch.evaluate, uv)
    return pt, lin(e0), lin(e1_b)


def _jax_surface_point_and_normal(
    patch: AbstractSurfacePatch, uv: Array, /
) -> tuple[Array, Array]:
    """Pure-JAX ``(pt, unit_normal)`` using only 1st derivatives."""
    pt, su, sv = _jax_surface_val_and_partials(patch, uv)
    m = jnp.cross(su, sv)
    return pt, m / _safe_norm(m)


def _jax_surface_differential(
    patch: AbstractSurfacePatch, uv: Array, /
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Pure-JAX point, 1st/2nd partials, unit normal, and normal partials at ``uv``."""
    zero = jnp.zeros((3,), dtype=jnp.float64)
    u, v = uv[0], uv[1]
    if isinstance(patch, PlanePatch):
        su = patch.first_axis
        sv = patch.second_axis
        pt = patch.origin + u * su + v * sv
        m = jnp.cross(su, sv)
        n = m / _safe_norm(m)
        return pt, su, sv, zero, zero, zero, n, zero, zero
    if isinstance(patch, CylinderPatch):
        e1, e2, ax, r = (
            patch.first_axis,
            patch.second_axis,
            patch.axis,
            patch.radius,
        )
        c, s = jnp.cos(u), jnp.sin(u)
        radial = c * e1 + s * e2
        pt = patch.origin + r * radial + v * ax
        su = r * (-s * e1 + c * e2)
        sv = ax
        suu, suv, svv = -r * radial, zero, zero
    elif isinstance(patch, ConePatch):
        e1, e2, ax = patch.first_axis, patch.second_axis, patch.axis
        tan_a = jnp.tan(patch.semi_angle)
        rad = patch.reference_radius + v * tan_a
        c, s = jnp.cos(u), jnp.sin(u)
        radial = c * e1 + s * e2
        radial_u = -s * e1 + c * e2
        pt = patch.origin + v * ax + rad * radial
        su = rad * radial_u
        sv = ax + tan_a * radial
        suu, suv, svv = -rad * radial, tan_a * radial_u, zero
    elif isinstance(patch, SpherePatch):
        e1, e2, ax, r = (
            patch.first_axis,
            patch.second_axis,
            patch.axis,
            patch.radius,
        )
        cu, su_v = jnp.cos(u), jnp.sin(u)
        cv, sv_v = jnp.cos(v), jnp.sin(v)
        eq = cu * e1 + su_v * e2
        eq_u = -su_v * e1 + cu * e2
        dir_v = cv * eq + sv_v * ax
        pt = patch.center + r * dir_v
        su = (r * cv) * eq_u
        sv = r * (-sv_v * eq + cv * ax)
        suu = -(r * cv) * eq
        suv = -(r * sv_v) * eq_u
        svv = -r * dir_v
    elif isinstance(patch, TorusPatch):
        e1, e2, ax = patch.first_axis, patch.second_axis, patch.axis
        rmaj, rmin = patch.major_radius, patch.minor_radius
        cu, su_v = jnp.cos(u), jnp.sin(u)
        cv, sv_v = jnp.cos(v), jnp.sin(v)
        radial = cu * e1 + su_v * e2
        radial_u = -su_v * e1 + cu * e2
        rho = rmaj + rmin * cv
        pt = patch.center + rho * radial + (rmin * sv_v) * ax
        su = rho * radial_u
        sv = rmin * (-sv_v * radial + cv * ax)
        suu = -rho * radial
        suv = -(rmin * sv_v) * radial_u
        svv = -rmin * (cv * radial + sv_v * ax)
    else:
        e0 = jnp.asarray((1.0, 0.0), dtype=jnp.float64)
        e1_b = jnp.asarray((0.0, 1.0), dtype=jnp.float64)

        def eval_val_and_jac(x: Array) -> tuple[Array, Array]:
            p_val, lin1 = jax.linearize(patch.evaluate, x)
            return p_val, jnp.stack((lin1(e0), lin1(e1_b)), axis=1)

        (pt, jac), lin2 = jax.linearize(eval_val_and_jac, uv)
        _, djac_du = lin2(e0)
        _, djac_dv = lin2(e1_b)
        su, sv = jac[:, 0], jac[:, 1]
        suu, suv, svv = djac_du[:, 0], djac_du[:, 1], djac_dv[:, 1]

    m = jnp.cross(su, sv)
    mlen = _safe_norm(m)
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
    det_safe = jnp.where(jnp.abs(det) > 1.0e-30, det, 1.0)
    b0 = jnp.dot(t_hat, su)
    b1 = jnp.dot(t_hat, sv)
    du = (g_ff * b0 - f_ff * b1) / det_safe
    dv = (e_ff * b1 - f_ff * b0) / det_safe
    denom = e_ff * du * du + 2.0 * f_ff * du * dv + g_ff * dv * dv
    denom_safe = jnp.where(jnp.abs(denom) > 1.0e-30, denom, 1.0)
    l_sf = jnp.dot(suu, n)
    m_sf = jnp.dot(suv, n)
    k_sf = jnp.dot(svv, n)
    numer = l_sf * du * du + 2.0 * m_sf * du * dv + k_sf * dv * dv
    return sign * numer / denom_safe


def _jax_surface_second_directional_deriv(
    patch: AbstractSurfacePatch, uv: Array, direction_3d: Array, /
) -> Array:
    """Pure-JAX second directional derivative D^2 S(uv)[du, du] matching direction_3d."""
    _, su, sv, suu, suv, svv, _, _, _ = _jax_surface_differential(patch, uv)
    e_ff = jnp.dot(su, su)
    f_ff = jnp.dot(su, sv)
    g_ff = jnp.dot(sv, sv)
    det = e_ff * g_ff - f_ff * f_ff
    det_safe = jnp.where(jnp.abs(det) > 1.0e-30, det, 1.0)
    b0 = jnp.dot(direction_3d, su)
    b1 = jnp.dot(direction_3d, sv)
    du = (g_ff * b0 - f_ff * b1) / det_safe
    dv = (e_ff * b1 - f_ff * b0) / det_safe
    return du * du * suu + 2.0 * du * dv * suv + dv * dv * svv


def _plane_uv_jax(patch: PlanePatch, point: Array, /) -> Array:
    diff = point - patch.origin
    return jnp.stack(
        (
            jnp.dot(diff, patch.first_axis) / jnp.dot(patch.first_axis, patch.first_axis),
            jnp.dot(diff, patch.second_axis)
            / jnp.dot(patch.second_axis, patch.second_axis),
        )
    )


def _jax_project_point_to_patch(
    patch: AbstractSurfacePatch, point: Array, uv_init: Array, /
) -> Array:
    """Pure-JAX closest-point projection of a 3D point onto patch with IFT derivatives."""
    if isinstance(patch, PlanePatch):
        return _plane_uv_jax(patch, point)

    eye2 = 1.0e-18 * jnp.eye(2, dtype=jnp.float64)

    def residual(uv: Array) -> Array:
        s_pt, su, sv = _jax_surface_val_and_partials(patch, uv)
        diff = s_pt - point
        return jnp.stack((jnp.dot(su, diff), jnp.dot(sv, diff)))

    def primal_solve(_fn: Callable[[Array], Array], guess: Array) -> Array:
        def body(_: int | Array, uv: Array) -> Array:
            s_pt, su, sv = _jax_surface_val_and_partials(patch, uv)
            jac = jnp.stack((su, sv), axis=1)
            diff = s_pt - point
            rhs = jac.T @ diff
            g_mat = jac.T @ jac + eye2
            res = solve_small_linear(_SMALL_PLAN_2, g_mat, rhs)
            converged = jnp.linalg.norm(rhs) <= 1.0e-13
            step = jnp.where(res.successful & ~converged, res.value, 0.0)
            return uv - step

        return jax.lax.fori_loop(0, 6, body, guess)

    return _solve_small_root_ift(2, residual, uv_init, primal_solve)


def _jax_project_point_to_curve(
    curve: AbstractCurve, point: Array, t_init: Array, /
) -> Array:
    """Pure-JAX closest-point projection of a point onto curve using LocalRootPlan IFT."""

    def residual(t: Array) -> Array:
        c_pt, lin = jax.linearize(curve.evaluate, t)
        dc = lin(jnp.asarray(1.0, dtype=jnp.float64))
        return jnp.dot(c_pt - point, dc)

    return _SCALAR_ROOT_CURVE_PROJ.solve(residual, t_init)


def _bernstein_elevation_jax(from_deg: int, to_deg: int, /) -> Array:
    if from_deg == to_deg:
        return jnp.eye(from_deg + 1, dtype=jnp.float64)
    return jnp.asarray(bernstein_elevation_matrix(from_deg, to_deg), dtype=jnp.float64)


def _jax_rational_arc_to_quartic(p0: Array, p1: Array, p2: Array, w1: Array, /) -> Array:
    """Pure-JAX 3-DOF point-to-curve quartic conversion with IFT derivatives."""
    p_mid = 0.5 * (p0 + p2)
    v_bis = p1 - p_mid
    d1 = p1 - p0
    d2 = p1 - p2
    w_eff = jnp.where(w1 < 1.0e-6, 1.0e-6, w1)
    a0_init = 0.5 * w_eff
    a1_init = 0.5 * w_eff
    mid_arc = (p0 + 2.0 * w_eff * p1 + p2) / (2.0 + 2.0 * w_eff)
    bis_sq = jnp.maximum(jnp.dot(v_bis, v_bis), 1.0e-28)
    c_init = (
        jnp.dot(
            (
                (16.0 / 6.0) * mid_arc
                - (5.0 / 6.0) * (p0 + p2)
                - (4.0 / 6.0) * (a0_init * d1 + a1_init * d2)
            )
            - p_mid,
            v_bis,
        )
        / bis_sq
    )

    ts_fit = jnp.linspace(0.08, 0.92, 13, dtype=jnp.float64)
    om_fit = 1.0 - ts_fit
    c0_arr = om_fit**4
    c1_arr = 4.0 * (om_fit**3) * ts_fit
    c2_arr = 6.0 * (om_fit**2) * (ts_fit**2)
    c3_arr = 4.0 * om_fit * (ts_fit**3)
    c4_arr = ts_fit**4
    eye3 = 1.0e-16 * jnp.eye(3, dtype=jnp.float64)

    def eval_rq_and_deriv(v: Array) -> tuple[Array, Array]:
        om = 1.0 - v
        b0 = om * om
        b1 = 2.0 * v * om * w_eff
        b2 = v * v
        denom = b0 + b1 + b2
        pt = (b0 * p0 + b1 * p1 + b2 * p2) / denom
        db0 = -2.0 * om
        db1 = 2.0 * w_eff * (1.0 - 2.0 * v)
        db2 = 2.0 * v
        dden = db0 + db1 + db2
        dnum = db0 * p0 + db1 * p1 + db2 * p2
        dpt = (dnum - dden * pt) / denom
        return pt, dpt

    def closest_rq(q_pt: Array, v_init: Array) -> tuple[Array, Array]:
        def proj_residual(v: Array) -> Array:
            r_v, dr_v = eval_rq_and_deriv(v)
            return jnp.dot(r_v - q_pt, dr_v)

        v_star = _SCALAR_ROOT_CLOSEST_RQ.solve(proj_residual, v_init)
        v_clamped = jnp.where(v_star < 0.0, 0.0, jnp.where(v_star > 1.0, 1.0, v_star))
        return eval_rq_and_deriv(v_clamped)

    def one_sample(
        u: Array,
        c0: Array,
        c1: Array,
        c2: Array,
        c3: Array,
        c4: Array,
        ctrl_cur: Array,
    ) -> tuple[Array, Array]:
        q_u = (
            c0 * ctrl_cur[0]
            + c1 * ctrl_cur[1]
            + c2 * ctrl_cur[2]
            + c3 * ctrl_cur[3]
            + c4 * ctrl_cur[4]
        )
        r_near, dr_near = closest_rq(q_u, u)
        res = r_near - q_u
        jac = jnp.stack((c1 * d1, c3 * d2, c2 * v_bis), axis=1)
        dr_norm = _safe_norm(dr_near)
        t_hat = dr_near / dr_norm
        jac_perp = jac - t_hat[:, None] * (t_hat[None, :] @ jac)
        res_perp = res - jnp.dot(t_hat, res) * t_hat
        use_perp = dr_norm > 1.0e-14
        j_use = jnp.where(use_perp, jac_perp, jac)
        r_use = jnp.where(use_perp, res_perp, res)
        return j_use.T @ j_use, j_use.T @ r_use

    def assemble_normal_eqs(theta: Array) -> tuple[Array, Array]:
        ctrl_cur = jnp.stack(
            (p0, p0 + theta[0] * d1, p_mid + theta[2] * v_bis, p2 + theta[1] * d2, p2),
            axis=0,
        )
        hs, rhss = jax.vmap(
            lambda u, c0, c1, c2, c3, c4: one_sample(u, c0, c1, c2, c3, c4, ctrl_cur)
        )(ts_fit, c0_arr, c1_arr, c2_arr, c3_arr, c4_arr)
        return jnp.sum(hs, axis=0) + eye3, jnp.sum(rhss, axis=0)

    def stationarity_residual(theta: Array) -> Array:
        _, rhs = assemble_normal_eqs(theta)
        return rhs - 1.0e-16 * theta

    def primal_gn(_fn: Callable[[Array], Array], guess: Array) -> Array:
        def body(_: int | Array, theta: Array) -> Array:
            h_mat, rhs = assemble_normal_eqs(theta)
            res = solve_small_linear(_SMALL_PLAN_3, h_mat, rhs)
            step = jnp.where(res.successful, res.value, 0.0)
            nxt = theta + step
            a0_c = jnp.where(
                nxt[0] < 1.0e-4, 1.0e-4, jnp.where(nxt[0] > 0.99, 0.99, nxt[0])
            )
            a1_c = jnp.where(
                nxt[1] < 1.0e-4, 1.0e-4, jnp.where(nxt[1] > 0.99, 0.99, nxt[1])
            )
            cv_c = jnp.where(nxt[2] < -0.5, -0.5, jnp.where(nxt[2] > 2.0, 2.0, nxt[2]))
            return jnp.stack((a0_c, a1_c, cv_c))

        return jax.lax.fori_loop(0, 8, body, guess)

    theta0 = jnp.stack((a0_init, a1_init, c_init))
    theta_star = _solve_small_root_ift(3, stationarity_residual, theta0, primal_gn)
    ctrl3 = jnp.stack(
        (
            p0,
            p0 + theta_star[0] * d1,
            p_mid + theta_star[2] * v_bis,
            p2 + theta_star[1] * d2,
            p2,
        ),
        axis=0,
    )
    elev_mat = _bernstein_elevation_jax(2, 4)
    ctrl_elev = elev_mat @ jnp.stack((p0, p1, p2), axis=0)
    return jnp.where(w1 >= 1.0 - 1.0e-12, ctrl_elev, ctrl3)


def _jax_convert_ribbon_to_quartic(
    ctrl: Array, weights: Array, grev_mat: Array, grev_lu: PreparedFactorization, /
) -> tuple[Array, Array]:
    """Pure-JAX post-loft quartic conversion using one multi-RHS factored solve."""
    w_eval = grev_mat @ weights.T  # (nv, 3)
    hw_eval = contract("ij,ujc->iuc", grev_mat, ctrl * weights[:, :, None])  # (nv, 3, 3)
    p_eval = hw_eval / w_eval[:, :, None]
    w_denom = jnp.maximum(w_eval[:, 0] * w_eval[:, 2], 1.0e-30)
    w1_norm = w_eval[:, 1] / jnp.sqrt(w_denom)
    q_stations = jax.vmap(_jax_rational_arc_to_quartic)(
        p_eval[:, 0, :], p_eval[:, 1, :], p_eval[:, 2, :], w1_norm
    )  # (nv, 5, 3)
    mids = _solve_factored_rhs(grev_lu, q_stations[:, 1:4, :])  # (nv, 3, 3)
    new_ctrl = jnp.stack((ctrl[0], mids[:, 0], mids[:, 1], mids[:, 2], ctrl[2]), axis=0)
    new_weights = jnp.ones((5, ctrl.shape[1]), dtype=jnp.float64)
    return new_ctrl, new_weights


def _jax_rational_arc_to_quintic(p0: Array, p1: Array, p2: Array, w1: Array, /) -> Array:
    """Pure-JAX exact-G2 quintic conic conversion solved with LocalRootPlan IFT."""
    is_quad = w1 >= 1.0 - 1.0e-10
    c = jnp.where(is_quad, jnp.asarray(0.99, dtype=jnp.float64), w1)
    s = jnp.sqrt(jnp.maximum(1.0 - c * c, 1.0e-20))
    phi = jnp.arccos(c)
    a_init = 0.4 * phi

    def circle_residual(a: Array) -> Array:
        u2 = (1.6 * (1.0 - c) + 1.25 * c * a * a) / s - 0.5 * a
        q1x = c + a * s
        q1y = -s + a * c
        q2x = c + u2 * s - 1.25 * a * a * c
        q2y = -s + u2 * c + 1.25 * a * a * s
        qx = (244.0 * c + 420.0 * q1x + 360.0 * q2x) / 1024.0
        qy = (-242.0 * s + 390.0 * q1y + 180.0 * q2y) / 1024.0
        return qx * qx + qy * qy - 1.0

    a = _SCALAR_ROOT_QUINTIC_ARC.solve(circle_residual, a_init)
    u2 = (1.6 * (1.0 - c) + 1.25 * c * a * a) / s - 0.5 * a
    q2x = c + u2 * s - 1.25 * a * a * c
    q2y = -s + u2 * c + 1.25 * a * a * s
    alpha1 = jnp.where(is_quad, jnp.asarray(0.4, dtype=jnp.float64), (a * c) / s)
    lam1 = jnp.where(
        is_quad, jnp.asarray(0.6, dtype=jnp.float64), (c * (q2x - c)) / (s * s)
    )
    y_rat = q2y / s
    lam0 = jnp.where(
        is_quad, jnp.asarray(0.3, dtype=jnp.float64), 0.5 * (1.0 - lam1 - y_rat)
    )
    lam2 = jnp.where(
        is_quad, jnp.asarray(0.1, dtype=jnp.float64), 0.5 * (1.0 - lam1 + y_rat)
    )
    return jnp.stack(
        (
            p0,
            p0 + alpha1 * (p1 - p0),
            lam0 * p0 + lam1 * p1 + lam2 * p2,
            lam2 * p0 + lam1 * p1 + lam0 * p2,
            p2 + alpha1 * (p1 - p2),
            p2,
        ),
        axis=0,
    )


def _jax_convert_ribbon_to_quintic(
    ctrl: Array, weights: Array, grev_mat: Array, grev_lu: PreparedFactorization, /
) -> tuple[Array, Array]:
    """Pure-JAX post-loft quintic conversion using one multi-RHS factored solve."""
    w_eval = grev_mat @ weights.T  # (nv, 3)
    hw_eval = contract("ij,ujc->iuc", grev_mat, ctrl * weights[:, :, None])  # (nv, 3, 3)
    p_eval = hw_eval / w_eval[:, :, None]
    w_denom = jnp.maximum(w_eval[:, 0] * w_eval[:, 2], 1.0e-30)
    w1_norm = w_eval[:, 1] / jnp.sqrt(w_denom)
    q_stations = jax.vmap(_jax_rational_arc_to_quintic)(
        p_eval[:, 0, :], p_eval[:, 1, :], p_eval[:, 2, :], w1_norm
    )  # (nv, 6, 3)
    mids = _solve_factored_rhs(grev_lu, q_stations[:, 1:5, :])  # (nv, 4, 3)
    new_ctrl = jnp.stack(
        (ctrl[0], mids[:, 0], mids[:, 1], mids[:, 2], mids[:, 3], ctrl[2]), axis=0
    )
    new_weights = jnp.ones((6, ctrl.shape[1]), dtype=jnp.float64)
    return new_ctrl, new_weights


def _jax_solve_rb_station(
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    sign1: float,
    sign2: float,
    profile: BlendProfileMode,
    r_val: Array,
    dr_val: Array,
    e_p: Array,
    e_dp: Array,
    e_d2p: Array,
    q0: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve one rolling-ball station with exact implicit-function differentiation.

    Returns ``(uv1 (2,), uv2 (2,), cross_pts (num_u, 3), cross_w (num_u,))``.
    """
    r1 = sign1 * r_val
    r2 = sign2 * r_val
    zero = jnp.asarray(0.0, dtype=jnp.float64)

    def rb_residual(q: Array) -> Array:
        p1, n1 = _jax_surface_point_and_normal(surf1, q[:2])
        p2, n2 = _jax_surface_point_and_normal(surf2, q[2:])
        c1 = p1 + r1 * n1
        c2 = p2 + r2 * n2
        f3 = jnp.dot(c1 - e_p, e_dp)
        return jnp.concatenate((c1 - c2, f3[None]))

    def rb_system(q: Array) -> tuple[Array, Array]:
        p1, s1u, s1v, _, _, _, n1, n1u, n1v = _jax_surface_differential(surf1, q[:2])
        p2, s2u, s2v, _, _, _, n2, n2u, n2v = _jax_surface_differential(surf2, q[2:])
        c1 = p1 + r1 * n1
        c2 = p2 + r2 * n2
        c1u = s1u + r1 * n1u
        c1v = s1v + r1 * n1v
        c2u = s2u + r2 * n2u
        c2v = s2v + r2 * n2v
        f_vec = jnp.concatenate((c1 - c2, jnp.dot(c1 - e_p, e_dp)[None]))
        j_top = jnp.stack((c1u, c1v, -c2u, -c2v), axis=1)
        j_bot = jnp.stack((jnp.dot(c1u, e_dp), jnp.dot(c1v, e_dp), zero, zero))
        jac = jnp.concatenate((j_top, j_bot[None, :]), axis=0)
        return f_vec, jac

    def primal_newton(_fn: Callable[[Array], Array], guess: Array) -> Array:
        def body(_: int | Array, q_cur: Array) -> Array:
            f_vec, jac = rb_system(q_cur)
            res = solve_small_linear(_SMALL_PLAN_4, jac, f_vec)
            converged = jnp.linalg.norm(f_vec) <= 1.0e-13
            step = jnp.where(res.successful & ~converged, res.value, 0.0)
            return q_cur - step

        return jax.lax.fori_loop(0, 5, body, guess)

    q = _solve_small_root_ift(4, rb_residual, q0, primal_newton)

    p1, s1u, s1v, s1uu, s1uv, s1vv, n1, n1u, n1v = _jax_surface_differential(surf1, q[:2])
    p2, s2u, s2v, s2uu, s2uv, s2vv, n2, n2u, n2v = _jax_surface_differential(surf2, q[2:])
    spine = 0.5 * ((p1 + r1 * n1) + (p2 + r2 * n2))

    c1u = s1u + r1 * n1u
    c1v = s1v + r1 * n1v
    c2u = s2u + r2 * n2u
    c2v = s2v + r2 * n2v
    j_top = jnp.stack((c1u, c1v, -c2u, -c2v), axis=1)
    j_bot = jnp.stack((jnp.dot(c1u, e_dp), jnp.dot(c1v, e_dp), zero, zero))
    jac = jnp.concatenate((j_top, j_bot[None, :]), axis=0)

    neg_dg_top = -dr_val * (sign1 * n1 - sign2 * n2)
    term3 = sign1 * dr_val * n1 - e_dp
    neg_dg_3 = -(jnp.dot(term3, e_dp) + jnp.dot(spine - e_p, e_d2p))
    neg_dg = jnp.concatenate((neg_dg_top, neg_dg_3[None]))
    dq_ds = solve_small_linear(_SMALL_PLAN_4, jac, neg_dg).value
    dp1 = s1u * dq_ds[0] + s1v * dq_ds[1]
    dspine = dp1 + sign1 * dr_val * n1 + r1 * (n1u * dq_ds[0] + n1v * dq_ds[1])
    speed_c = _safe_norm(dspine)
    t_c = dspine / speed_c
    d_shift = -(r_val * dr_val) / speed_c
    rho = jnp.sqrt(jnp.maximum(r_val * r_val - d_shift * d_shift, 1.0e-30))
    center_m = spine + d_shift * t_c
    r1_vec = p1 - center_m
    r2_vec = p2 - center_m
    e1 = r1_vec / rho
    e2 = r2_vec / rho
    cos_raw = jnp.dot(e1, e2)
    cos_theta = jnp.where(
        cos_raw < -1.0 + 1.0e-12,
        -1.0 + 1.0e-12,
        jnp.where(cos_raw > 1.0 - 1.0e-12, 1.0 - 1.0e-12, cos_raw),
    )
    w1 = jnp.sqrt(jnp.maximum(0.5 * (1.0 + cos_theta), 1.0e-30))
    q_int = center_m + (r1_vec + r2_vec) / (1.0 + cos_theta)

    if profile == "circular_g1":
        pts = jnp.stack((p1, q_int, p2), axis=0)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        wts = jnp.stack((one, w1, one))
        return q[:2], q[2:], pts, wts

    t1_raw = q_int - p1
    t2_raw = p2 - q_int
    leg = _safe_norm(t1_raw)
    t1_hat = t1_raw / leg
    t2_hat = t2_raw / _safe_norm(t2_raw)
    theta = jnp.arccos(cos_theta)
    leg_eff = jnp.where(leg < 0.75 * rho * theta, leg, 0.75 * rho * theta)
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
    """Solve one chamfer contact station via VectorLocalRootPlan IFT."""

    def solve_one(
        surf: AbstractSurfacePatch, dist: Array, uv_init: Array
    ) -> tuple[Array, Array]:
        d2_target = dist * dist

        def residual(uv: Array) -> Array:
            diff = surf.evaluate(uv) - e_p
            return jnp.stack((jnp.dot(diff, diff) - d2_target, jnp.dot(diff, e_dp)))

        uv_star = _VEC2_ROOT_CHAMFER.solve(residual, uv_init)
        return uv_star, surf.evaluate(uv_star)

    uv1, p1 = solve_one(surf1, d1, q0[:2])
    uv2, p2 = solve_one(surf2, d2, q0[2:])
    pts = jnp.stack((p1, p2), axis=0)
    wts = jnp.ones((2,), dtype=jnp.float64)
    return uv1, uv2, pts, wts


def _jax_eval_bspline_curve_1d(
    ctrl: Array, knots: Array, degree: int, s: Array, /
) -> Array:
    b = _realized_bspline_basis(knots, degree, ctrl.shape[0], s)
    return jnp.sum(b[:, None] * ctrl, axis=0)


def _jax_eval_bspline_curve_and_deriv(
    ctrl: Array, knots: Array, degree: int, s: Array, /
) -> tuple[Array, Array]:
    def eval_one(t: Array) -> Array:
        return _jax_eval_bspline_curve_1d(ctrl, knots, degree, t)

    val, lin = jax.linearize(eval_one, s)
    return val, lin(jnp.asarray(1.0, dtype=jnp.float64))


def _jax_eval_bspline_surface_homogeneous(
    ctrl: Array,
    weights: Array,
    u_knots: Array,
    v_knots: Array,
    u_deg: int,
    v_deg: int,
    uv: Array,
    /,
) -> tuple[Array, Array]:
    """Return homogeneous ``(hw (3,), w ())`` of a rational B-spline surface at ``uv``."""
    bu = _realized_bspline_basis(u_knots, u_deg, ctrl.shape[0], uv[0])
    bv = _realized_bspline_basis(v_knots, v_deg, ctrl.shape[1], uv[1])
    w_uv = contract("i,ij,j->", bu, weights, bv)
    hw_uv = contract("i,ijc,j->c", bu, ctrl * weights[:, :, None], bv)
    return hw_uv, w_uv


def _jax_eval_bspline_surface(
    ctrl: Array,
    weights: Array,
    u_knots: Array,
    v_knots: Array,
    u_deg: int,
    v_deg: int,
    u: Array,
    v: Array,
    /,
) -> Array:
    hw, w = _jax_eval_bspline_surface_homogeneous(
        ctrl, weights, u_knots, v_knots, u_deg, v_deg, jnp.stack((u, v))
    )
    return hw / w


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
    """Pure-JAX 2D B-spline rail intersection via VectorLocalRootPlan IFT."""

    def residual(s_pair: Array) -> Array:
        p1 = _jax_eval_bspline_curve_1d(ctrl1, knots1, deg1, s_pair[0])
        p2 = _jax_eval_bspline_curve_1d(ctrl2, knots2, deg2, s_pair[1])
        return p1 - p2

    s_star = _VEC2_ROOT_RAIL_INTERSECT.solve(residual, jnp.stack((s1_0, s2_0)))
    p1 = _jax_eval_bspline_curve_1d(ctrl1, knots1, deg1, s_star[0])
    p2 = _jax_eval_bspline_curve_1d(ctrl2, knots2, deg2, s_star[1])
    return s_star[0], s_star[1], 0.5 * (p1 + p2)


def _jax_eval_ribbon_at_v(
    ctrl: Array, weights: Array, v_knots: Array, v_deg: int, v_val: Array, /
) -> tuple[Array, Array, Array]:
    """Return rational u-slice control points, d/dv, and d^2/dv^2 at ``v_val``."""
    nv = ctrl.shape[1]
    one = jnp.asarray(1.0, dtype=jnp.float64)

    def eval_slice(t: Array) -> Array:
        b = _realized_bspline_basis(v_knots, v_deg, nv, t)
        wb = weights * b[None, :]
        denom = jnp.sum(wb, axis=1, keepdims=True)
        return jnp.sum(wb[:, :, None] * ctrl, axis=1) / denom

    def eval_val_and_d1(t: Array) -> tuple[Array, Array]:
        val_t, lin1 = jax.linearize(eval_slice, t)
        return val_t, lin1(one)

    (val, d1), lin2 = jax.linearize(eval_val_and_d1, v_val)
    _, d2 = lin2(one)
    return val, d1, d2


def _jax_solve_along_axis1(fac: PreparedFactorization, rhs: Array, /) -> Array:
    """Solve ``A X = rhs`` along axis 1 for ``(nu, nv)`` or ``(nu, nv, nc)``."""
    if rhs.ndim == 2:
        return _solve_factored_rhs(fac, rhs.T).T
    nu, nv, nc = rhs.shape
    sol = _solve_factored_rhs(fac, rhs.transpose(1, 0, 2).reshape((nv, nu * nc)))
    return sol.reshape((nv, nu, nc)).transpose(1, 0, 2)


def _jax_reparam_ribbon_and_rails_v(
    ctrl: Array,
    weights: Array,
    r1_uv: Array,
    r2_uv: Array,
    orig_v_knots: Array,
    v_deg: int,
    s_start: Array,
    s_end: Array,
    target_greville: Array,
    target_lu: PreparedFactorization,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Reparameterize ribbon and both 2D rails onto target knots in one multi-RHS solve."""
    nu, nv_orig, nc = ctrl.shape
    nv_tgt = target_greville.shape[0]
    s_eval = s_start + target_greville * (s_end - s_start)
    b_mat = jax.vmap(lambda t: _realized_bspline_basis(orig_v_knots, v_deg, nv_orig, t))(
        s_eval
    )  # (nv_tgt, nv_orig)
    w_eval = b_mat @ weights.T  # (nv_tgt, nu)
    hw_eval = contract("tj,ujc->tuc", b_mat, ctrl * weights[:, :, None]).reshape(
        (nv_tgt, nu * nc)
    )
    r1_eval = b_mat @ r1_uv  # (nv_tgt, 2)
    r2_eval = b_mat @ r2_uv  # (nv_tgt, 2)
    packed = jnp.concatenate((w_eval, hw_eval, r1_eval, r2_eval), axis=1)
    solved = _solve_factored_rhs(target_lu, packed)
    c_w = nu
    c_hw = c_w + nu * nc
    new_w = solved[:, :c_w].T  # (nu, nv_tgt)
    new_hw = solved[:, c_w:c_hw].reshape((nv_tgt, nu, nc)).transpose(1, 0, 2)
    r1_new = solved[:, c_hw : c_hw + 2]
    r2_new = solved[:, c_hw + 2 : c_hw + 4]
    return new_hw / new_w[:, :, None], new_w, r1_new, r2_new


def _jax_extend_radius_law(
    law: BlendRadiusLaw,
    pad_lo: float,
    pad_hi: float,
    ext_law_us: Array | None,
    ext_law_knots: tuple[float, ...],
    ext_law_lu: PreparedFactorization | None,
    /,
) -> BlendRadiusLaw:
    """Pure-JAX differentiable counterpart of ``BlendRadiusLaw.extend_linear``."""
    if pad_lo == 0.0 and pad_hi == 0.0:
        return law
    total = 1.0 + pad_lo + pad_hi
    match law.kind:
        case "constant":
            return law
        case "linear":
            slope = law.r1 - law.r0
            new_r0 = jnp.maximum(
                jnp.asarray(1.0e-6, dtype=jnp.float64), law.r0 - pad_lo * slope
            )
            new_r1 = jnp.maximum(
                jnp.asarray(1.0e-6, dtype=jnp.float64), law.r1 + pad_hi * slope
            )
            return BlendRadiusLaw.linear(new_r0, new_r1)
        case "cubic_hermite" | "bspline":
            if ext_law_us is None or ext_law_lu is None:
                raise RuntimeError(
                    "Missing precomputed extension factorization for radius law."
                )
            zero = jnp.asarray(0.0, dtype=jnp.float64)
            one = jnp.asarray(1.0, dtype=jnp.float64)
            r0_v = law.evaluate(zero)
            r1_v = law.evaluate(one)
            d0_v = law.derivative(zero)
            d1_v = law.derivative(one)
            s_orig = -pad_lo + ext_law_us * total
            s_clamped = jnp.where(s_orig < 0.0, 0.0, jnp.where(s_orig > 1.0, 1.0, s_orig))
            r_in = law.evaluate(s_clamped)
            vals = jnp.where(
                s_orig < 0.0,
                jnp.maximum(1.0e-6, r0_v + s_orig * d0_v),
                jnp.where(
                    s_orig > 1.0,
                    jnp.maximum(1.0e-6, r1_v + (s_orig - 1.0) * d1_v),
                    r_in,
                ),
            )
            ctrl_ext = jnp.maximum(_solve_factored_rhs(ext_law_lu, vals), 1.0e-6)
            return BlendRadiusLaw.bspline(3, ext_law_knots, ctrl_ext)
        case unreachable:
            assert_never(unreachable)


def _jax_loft_stations(
    cross_pts: Array,
    cross_w: Array,
    uv1_s: Array,
    uv2_s: Array,
    colloc_lu: PreparedFactorization,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Loft ``(m, nu, 3)`` station points, weights, and rails in one multi-RHS solve."""
    m, nu, nc = cross_pts.shape
    hw_flat = (cross_pts * cross_w[:, :, None]).reshape((m, nu * nc))
    packed = jnp.concatenate((cross_w, hw_flat, uv1_s, uv2_s), axis=1)
    solved = _solve_factored_rhs(colloc_lu, packed)
    c_w = nu
    c_hw = c_w + nu * nc
    w_ctrl = solved[:, :c_w].T
    hw_ctrl = solved[:, c_w:c_hw].reshape((m, nu, nc)).transpose(1, 0, 2)
    ctrl = hw_ctrl / w_ctrl[:, :, None]
    r1_uv_c = solved[:, c_hw : c_hw + 2]
    r2_uv_c = solved[:, c_hw + 2 : c_hw + 4]
    return ctrl, w_ctrl, r1_uv_c, r2_uv_c


# ---------------------------------------------------------------------------
# PyTree records for compiled rolling-ball parameter map state
# ---------------------------------------------------------------------------


@final
class _CoonsFaceRecord(StrictModule):
    """Dynamic-safe PyTree record carrying one Coons curved support face spec."""

    src_face: int = eqx.field(static=True)
    ref_face: int = eqx.field(static=True)
    s_flipped: bool = eqx.field(static=True)
    side_kinds: tuple[str, str, str, str] = eqx.field(static=True)
    side_edge_indices: tuple[int, int, int, int] = eqx.field(static=True)
    side_rail_sides: tuple[int, int, int, int] = eqx.field(static=True)
    side_src_coedges: tuple[int, int, int, int] = eqx.field(static=True)
    side_reversed: tuple[bool, bool, bool, bool] = eqx.field(static=True)
    side_ref_t0: tuple[float, float, float, float] = eqx.field(static=True)
    side_ref_t1: tuple[float, float, float, float] = eqx.field(static=True)
    side_pin_3d: tuple[bool, bool, bool, bool] = eqx.field(static=True)
    side_ref_pcurves: tuple[AbstractCurve, AbstractCurve, AbstractCurve, AbstractCurve]


@final
class _BoundEndTrimData(StrictModule):
    """Compiled pure-JAX data for end-plane ribbon trimming on one blended edge."""

    pad_lo: float = eqx.field(static=True)
    pad_hi: float = eqx.field(static=True)
    w0_nom: float = eqx.field(static=True)
    w1_nom: float = eqx.field(static=True)
    has_ep0: bool = eqx.field(static=True)
    has_ep1: bool = eqx.field(static=True)
    u_degree: int = eqx.field(static=True)
    nv_trim: int = eqx.field(static=True)
    is_rational: bool = eqx.field(static=True)
    ext_law_knots: tuple[float, ...] = eqx.field(static=True)
    ext_s: Array
    ext_q0: Array
    ext_ep: Array
    ext_edp: Array
    ext_ed2p: Array
    ext_v_knots: Array
    ext_colloc_lu: PreparedFactorization
    trim_u_params: Array
    trim_u_knots: Array
    trim_u_basis_lu: PreparedFactorization
    trim_t_params: Array
    trim_v_knots: Array
    trim_mat_v_lu: PreparedFactorization
    ep0_origin: Array
    ep0_normal: Array
    ep1_origin: Array
    ep1_normal: Array
    ext_law_us: Array | None
    ext_law_lu: PreparedFactorization | None


@final
class _BoundCoonsFaceData(StrictModule):
    """Compiled pure-JAX data for one Coons-reparameterized curved support face."""

    src_face: int = eqx.field(static=True)
    ref_face: int = eqx.field(static=True)
    s_flipped: bool = eqx.field(static=True)
    side_kinds: tuple[str, str, str, str] = eqx.field(static=True)
    side_slots: tuple[int, int, int, int] = eqx.field(static=True)
    side_rail_sides: tuple[int, int, int, int] = eqx.field(static=True)
    side_src_coedges: tuple[int, int, int, int] = eqx.field(static=True)
    side_reversed: tuple[bool, bool, bool, bool] = eqx.field(static=True)
    side_is_linear: tuple[bool, bool, bool, bool] = eqx.field(static=True)
    side_t_start_ref: tuple[float, float, float, float] = eqx.field(static=True)
    side_t_end_ref: tuple[float, float, float, float] = eqx.field(static=True)
    s_params: Array
    t_params: Array
    mat_s_lu: PreparedFactorization
    mat_t_lu: PreparedFactorization
    side_ref_uv_start: tuple[Array, Array, Array, Array]
    side_ref_uv_end: tuple[Array, Array, Array, Array]
    side_refine_mat: tuple[Array | None, Array | None, Array | None, Array | None]


@final
class _BoundNonPlanarPCurveData(StrictModule):
    """Compiled projection seeds and factored Greville matrices for a non-planar face coedge."""

    coedge_index: int = eqx.field(static=True)
    edge_index: int = eqx.field(static=True)
    kind: str = eqx.field(static=True)  # "bspline" | "line"
    grev: Array
    mat_lu: PreparedFactorization
    uv_ref: Array


def _jax_refit_trimmed_ribbon_to_planes(
    ext_ctrl: Array,
    ext_w: Array,
    ext_r1_uv: Array,
    ext_r2_uv: Array,
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    trim: _BoundEndTrimData,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Pure-JAX end-plane trimming with IFT scalar roots and factored solves."""
    u_knots = trim.trim_u_knots
    v_knots = trim.ext_v_knots
    u_deg = trim.u_degree
    v_deg = 3

    def intersect_u_with_plane(
        u_val: Array, w_init: Array, origin: Array, normal: Array
    ) -> Array:
        def signed_dist(w_val: Array) -> Array:
            pt = _jax_eval_bspline_surface(
                ext_ctrl, ext_w, u_knots, v_knots, u_deg, v_deg, u_val, w_val
            )
            return jnp.dot(pt - origin, normal)

        w_star = _SCALAR_ROOT_PLANE_TRIM.solve(signed_dist, w_init)
        return jnp.where(w_star < 0.0, 0.0, jnp.where(w_star > 1.0, 1.0, w_star))

    w0_arr = jnp.full(trim.trim_u_params.shape, trim.w0_nom, dtype=jnp.float64)
    w1_arr = jnp.full(trim.trim_u_params.shape, trim.w1_nom, dtype=jnp.float64)
    if trim.has_ep0:
        w_start_u = jax.vmap(
            lambda u: intersect_u_with_plane(
                u,
                jnp.asarray(trim.w0_nom, dtype=jnp.float64),
                trim.ep0_origin,
                trim.ep0_normal,
            )
        )(trim.trim_u_params)
    else:
        w_start_u = w0_arr
    if trim.has_ep1:
        w_end_u = jax.vmap(
            lambda u: intersect_u_with_plane(
                u,
                jnp.asarray(trim.w1_nom, dtype=jnp.float64),
                trim.ep1_origin,
                trim.ep1_normal,
            )
        )(trim.trim_u_params)
    else:
        w_end_u = w1_arr

    t_p = trim.trim_t_params
    w_grid = (1.0 - t_p[None, :]) * w_start_u[:, None] + t_p[None, :] * w_end_u[:, None]
    grid_pts = jax.vmap(
        lambda u_val, w_row: jax.vmap(
            lambda w_val: _jax_eval_bspline_surface(
                ext_ctrl, ext_w, u_knots, v_knots, u_deg, v_deg, u_val, w_val
            )
        )(w_row)
    )(trim.trim_u_params, w_grid)  # (nu, nv_trim, 3)

    nu = ext_ctrl.shape[0]
    nv = trim.nv_trim
    if trim.is_rational and u_deg == 2:
        # Exact G1-conforming oblique planar conic slice per station.
        e0_uv = jnp.asarray((1.0, 0.0), dtype=jnp.float64)
        e1_uv = jnp.asarray((0.0, 1.0), dtype=jnp.float64)

        def eval_pt_and_partials(
            u_val: Array, w_val: Array
        ) -> tuple[Array, Array, Array]:
            def fn(uv_v: Array) -> Array:
                return _jax_eval_bspline_surface(
                    ext_ctrl, ext_w, u_knots, v_knots, u_deg, v_deg, uv_v[0], uv_v[1]
                )

            pt, lin = jax.linearize(fn, jnp.stack((u_val, w_val)))
            return pt, lin(e0_uv), lin(e1_uv)

        zero_u = jnp.asarray(0.0, dtype=jnp.float64)
        half_u = jnp.asarray(0.5, dtype=jnp.float64)
        one_u = jnp.asarray(1.0, dtype=jnp.float64)
        eye2 = 1.0e-18 * jnp.eye(2, dtype=jnp.float64)

        def solve_conic_slice(
            t_val: Array, w0_j: Array, w1_init: Array, w2_j: Array
        ) -> tuple[Array, Array]:
            p0, su0, sv0 = eval_pt_and_partials(zero_u, w0_j)
            p2, su2, sv2 = eval_pt_and_partials(one_u, w2_j)
            sv0_hat = sv0 / _safe_norm(sv0)
            n0_a = jnp.where(
                jnp.dot(trim.ep0_normal, sv0_hat) < 0.0,
                -trim.ep0_normal,
                trim.ep0_normal,
            )
            n1_a = jnp.where(
                jnp.dot(trim.ep1_normal, sv0_hat) < 0.0,
                -trim.ep1_normal,
                trim.ep1_normal,
            )
            c0_sl = jnp.dot(n0_a, sv0_hat)
            c1_sl = jnp.dot(n1_a, sv0_hat)
            c0_safe = jnp.where(jnp.abs(c0_sl) > 1.0e-14, c0_sl, 1.0)
            c1_safe = jnp.where(jnp.abs(c1_sl) > 1.0e-14, c1_sl, 1.0)
            m0_sl = n0_a / c0_safe if trim.has_ep0 else sv0_hat
            m1_sl = n1_a / c1_safe if trim.has_ep1 else sv0_hat
            n_raw = (1.0 - t_val) * m0_sl + t_val * m1_sl
            n_sl = n_raw / _safe_norm(n_raw)
            d_sv0 = jnp.dot(sv0, n_sl)
            d_sv2 = jnp.dot(sv2, n_sl)
            d_sv0_safe = jnp.where(jnp.abs(d_sv0) > 1.0e-14, d_sv0, 1.0)
            d_sv2_safe = jnp.where(jnp.abs(d_sv2) > 1.0e-14, d_sv2, 1.0)
            t0_dir = su0 - (jnp.dot(su0, n_sl) / d_sv0_safe) * sv0
            t2_dir = su2 - (jnp.dot(su2, n_sl) / d_sv2_safe) * sv2
            a_m = jnp.stack((t0_dir, t2_dir), axis=1)  # (3, 2)
            ab_sol = solve_small_linear(
                _SMALL_PLAN_2, a_m.T @ a_m + eye2, a_m.T @ (p2 - p0)
            ).value
            p1 = 0.5 * ((p0 + ab_sol[0] * t0_dir) + (p2 - ab_sol[1] * t2_dir))
            p_ref = 0.5 * (p0 + p2)

            def mid_plane_residual(w_val: Array) -> Array:
                pm = _jax_eval_bspline_surface(
                    ext_ctrl, ext_w, u_knots, v_knots, u_deg, v_deg, half_u, w_val
                )
                return jnp.dot(pm - p_ref, n_sl)

            w_m = _SCALAR_ROOT_CONIC_SLICE.solve(mid_plane_residual, w1_init)
            w_m = jnp.where(w_m < 0.0, 0.0, jnp.where(w_m > 1.0, 1.0, w_m))
            pm_c = _jax_eval_bspline_surface(
                ext_ctrl, ext_w, u_knots, v_knots, u_deg, v_deg, half_u, w_m
            )
            v_p1m = p1 - pm_c
            denom_w = jnp.maximum(jnp.dot(v_p1m, v_p1m), 1.0e-28)
            w1_j = jnp.dot(pm_c - p_ref, v_p1m) / denom_w
            return jnp.stack((p0, p1, p2), axis=0), w1_j

        slice_ctrl_t, w_samp_mid = jax.vmap(solve_conic_slice)(
            t_p, w_grid[0], w_grid[1], w_grid[2]
        )  # (nv, 3, 3), (nv,)
        slice_ctrl = slice_ctrl_t.transpose(1, 0, 2)  # (3, nv, 3)
        ones_v = jnp.ones((nv,), dtype=jnp.float64)
        w_samples = jnp.stack((ones_v, w_samp_mid, ones_v), axis=0)
        rhs_v = (slice_ctrl * w_samples[:, :, None]).transpose(1, 0, 2).reshape((nv, 9))
        packed_v = jnp.concatenate((w_samp_mid[:, None], rhs_v), axis=1)
        sol_v = _solve_factored_rhs(trim.trim_mat_v_lu, packed_v)
        new_w_mid = sol_v[:, 0]
        new_weights = jnp.stack((ones_v, new_w_mid, ones_v), axis=0)
        new_ctrl = (
            sol_v[:, 1:].reshape((nv, 3, 3)).transpose(1, 0, 2) / new_weights[:, :, None]
        )
    else:
        new_weights = jnp.ones((nu, nv), dtype=jnp.float64)
        slice_ctrl = _solve_factored_rhs(trim.trim_u_basis_lu, grid_pts)
        new_ctrl = _jax_solve_along_axis1(trim.trim_mat_v_lu, slice_ctrl)

    if trim.has_ep0:
        d0 = jnp.sum(
            (new_ctrl[:, 0, :] - trim.ep0_origin[None, :]) * trim.ep0_normal[None, :],
            axis=-1,
        )
        new_ctrl = new_ctrl.at[:, 0, :].set(
            new_ctrl[:, 0, :] - d0[:, None] * trim.ep0_normal[None, :]
        )
    if trim.has_ep1:
        d1 = jnp.sum(
            (new_ctrl[:, -1, :] - trim.ep1_origin[None, :]) * trim.ep1_normal[None, :],
            axis=-1,
        )
        new_ctrl = new_ctrl.at[:, -1, :].set(
            new_ctrl[:, -1, :] - d1[:, None] * trim.ep1_normal[None, :]
        )

    # Project trimmed rails onto surf1 and surf2 to obtain trimmed 2D rail p-curves.
    pts1 = grid_pts[0].at[0].set(new_ctrl[0, 0]).at[-1].set(new_ctrl[0, -1])
    pts2 = grid_pts[-1].at[0].set(new_ctrl[-1, 0]).at[-1].set(new_ctrl[-1, -1])
    h1_seeds = jax.vmap(
        lambda w_val: _jax_eval_bspline_curve_1d(ext_r1_uv, v_knots, v_deg, w_val)
    )(w_grid[0])
    h2_seeds = jax.vmap(
        lambda w_val: _jax_eval_bspline_curve_1d(ext_r2_uv, v_knots, v_deg, w_val)
    )(w_grid[-1])
    uv1_pts = jax.vmap(lambda pt, h: _jax_project_point_to_patch(surf1, pt, h))(
        pts1, h1_seeds
    )
    uv2_pts = jax.vmap(lambda pt, h: _jax_project_point_to_patch(surf2, pt, h))(
        pts2, h2_seeds
    )
    uv_pair_ctrl = _solve_factored_rhs(
        trim.trim_mat_v_lu, jnp.concatenate((uv1_pts, uv2_pts), axis=1)
    )
    return new_ctrl, new_weights, uv_pair_ctrl[:, :2], uv_pair_ctrl[:, 2:]


def _build_cubic_colloc_system(params: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Build clamped cubic B-spline knots and collocation matrix for sorted params on [0, 1]."""
    m = params.shape[0]
    v_deg = 3
    knots = np.zeros((m + v_deg + 1,), dtype=np.float64)
    for j in range(1, m - v_deg):
        knots[j + v_deg] = float(np.mean(params[j : j + v_deg]))
    knots[m:] = 1.0
    mat = bspline_basis_matrix(knots, v_deg, m, params)
    return knots, mat


def _greville_and_basis_matrix(
    knots: np.ndarray, degree: int, n_ctrl: int, /
) -> tuple[np.ndarray, np.ndarray]:
    grev = greville_abscissae(knots, degree)
    mat = bspline_basis_matrix(knots, degree, n_ctrl, grev)
    return grev, mat


def _normalize_knots_unit(knots: np.ndarray, degree: int, n_ctrl: int, /) -> np.ndarray:
    lo_k, hi_k = float(knots[degree]), float(knots[n_ctrl])
    kn = (knots - lo_k) / (hi_k - lo_k)
    kn[: degree + 1] = 0.0
    kn[-(degree + 1) :] = 1.0
    return kn


def _knot_refinement_matrix(
    src_knots_unit: np.ndarray,
    tgt_knots_unit: np.ndarray,
    degree: int,
    /,
) -> np.ndarray:
    """Exact linear operator M mapping cubic B-spline controls on src_knots -> tgt_knots."""
    n_src = src_knots_unit.shape[0] - degree - 1
    n_tgt = tgt_knots_unit.shape[0] - degree - 1
    tgt_grev, mat_tgt = _greville_and_basis_matrix(tgt_knots_unit, degree, n_tgt)
    b_src = bspline_basis_matrix(src_knots_unit, degree, n_src, tgt_grev)
    return np.linalg.solve(mat_tgt, b_src)


def _plane_origin_and_unit_normal(
    plane: PlanePatch | None, /
) -> tuple[np.ndarray, np.ndarray]:
    if plane is None:
        return (
            np.zeros((3,), dtype=np.float64),
            np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        )
    n_raw = np.cross(
        np.asarray(plane.first_axis, dtype=np.float64),
        np.asarray(plane.second_axis, dtype=np.float64),
    )
    return (
        np.asarray(plane.origin, dtype=np.float64),
        n_raw / float(np.linalg.norm(n_raw)),
    )


def _eval_guide_curve_jets(
    curve: AbstractCurve, t0: float, t1: float, s_j: Array, /
) -> tuple[Array, Array, Array]:
    dt = t1 - t0
    one = jnp.asarray(1.0, dtype=jnp.float64)

    def eval_c(s_val: Array) -> Array:
        return curve.evaluate(t0 + s_val * dt)

    def eval_c_and_d1(s_val: Array) -> tuple[Array, Array]:
        p, lin1 = jax.linearize(eval_c, s_val)
        return p, lin1(one)

    def eval_all(s_val: Array) -> tuple[Array, Array, Array]:
        (p, d1), lin2 = jax.linearize(eval_c_and_d1, s_val)
        _, d2 = lin2(one)
        return p, d1, d2

    return jax.vmap(eval_all)(s_j)


@final
class RollingBallBlendParameterMap(AbstractBRepParameterMap):
    """Differentiable parameter map for certified rolling-ball, variable-radius,
    G2 quintic, curved chamfer, and N-sided setback corner B-Rep solids.

    Supports constant radius, variable-radius law parameters (linear, cubic Hermite,
    and B-spline control values), chamfer setbacks/angles, and corner setback scale
    under ``jax.jit``, ``jax.jacfwd`` (JVP), and ``jax.jacrev`` (VJP).
    """

    source: BRepModel
    reference: BRepModel
    edge_indices: tuple[int, ...] = eqx.field(static=True)
    edge_f_left: tuple[int, ...] = eqx.field(static=True)
    edge_f_right: tuple[int, ...] = eqx.field(static=True)
    edge_signs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_ribbon_faces: tuple[int, ...] = eqx.field(static=True)
    edge_ribbon_orients: tuple[int, ...] = eqx.field(static=True)
    edge_u_flipped: tuple[bool, ...] = eqx.field(static=True)
    edge_station_s: tuple[Array, ...]
    edge_station_q0: tuple[Array, ...]
    edge_v_knots: tuple[Array, ...]
    edge_trim_v: tuple[tuple[float, float], ...] = eqx.field(static=True)
    edge_quartic: tuple[bool, ...] = eqx.field(static=True)
    edge_end_trim_active: tuple[bool, ...] = eqx.field(static=True)
    edge_end_trim_pad: tuple[tuple[float, float], ...] = eqx.field(static=True)
    edge_end_trim_planes: tuple[tuple[PlanePatch | None, PlanePatch | None], ...]
    edge_end_trim_guide: tuple[AbstractCurve | None, ...]
    edge_end_trim_guide_range: tuple[tuple[float, float], ...] = eqx.field(static=True)
    edge_end_trim_s: tuple[Array | None, ...]
    edge_end_trim_q0: tuple[Array | None, ...]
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
    corner_face_diverging: tuple[tuple[bool, ...], ...] = eqx.field(static=True)
    source_to_ref_face: tuple[int, ...] = eqx.field(static=True)
    coons_faces: tuple[_CoonsFaceRecord, ...]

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
        self.edge_u_flipped = spec.edge_u_flipped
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
        self.edge_end_trim_active = spec.edge_end_trim_active
        self.edge_end_trim_pad = spec.edge_end_trim_pad
        self.edge_end_trim_planes = spec.edge_end_trim_planes
        self.edge_end_trim_guide = spec.edge_end_trim_guide
        self.edge_end_trim_guide_range = spec.edge_end_trim_guide_range
        end_s_list: list[Array | None] = []
        end_q0_list: list[Array | None] = []
        for samp in spec.edge_end_trim_samples:
            if samp is None or samp.shape[0] == 0:
                end_s_list.append(None)
                end_q0_list.append(None)
            else:
                end_s_list.append(jnp.asarray(samp["s"], dtype=jnp.float64))
                end_q0_list.append(
                    jnp.asarray(
                        np.concatenate(
                            (
                                np.asarray(samp["uv1"], dtype=np.float64),
                                np.asarray(samp["uv2"], dtype=np.float64),
                            ),
                            axis=-1,
                        ),
                        dtype=jnp.float64,
                    )
                )
        self.edge_end_trim_s = tuple(end_s_list)
        self.edge_end_trim_q0 = tuple(end_q0_list)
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
        self.corner_face_diverging = spec.corner_face_diverging
        self.source_to_ref_face = spec.source_to_ref_face
        coons_records: list[_CoonsFaceRecord] = []
        for cf in spec.coons_faces:
            if not isinstance(cf, _CoonsFaceSpec):
                raise TypeError("coons_faces entries must be _CoonsFaceSpec instances.")
            s0, s1, s2, s3 = cf.sides
            coons_records.append(
                _CoonsFaceRecord(
                    src_face=cf.src_face,
                    ref_face=cf.ref_face,
                    s_flipped=cf.s_flipped,
                    side_kinds=(s0.kind, s1.kind, s2.kind, s3.kind),
                    side_edge_indices=(
                        s0.edge_index,
                        s1.edge_index,
                        s2.edge_index,
                        s3.edge_index,
                    ),
                    side_rail_sides=(
                        s0.rail_side,
                        s1.rail_side,
                        s2.rail_side,
                        s3.rail_side,
                    ),
                    side_src_coedges=(
                        s0.src_coedge,
                        s1.src_coedge,
                        s2.src_coedge,
                        s3.src_coedge,
                    ),
                    side_reversed=(
                        s0.reversed_along_side,
                        s1.reversed_along_side,
                        s2.reversed_along_side,
                        s3.reversed_along_side,
                    ),
                    side_ref_t0=(s0.ref_t0, s1.ref_t0, s2.ref_t0, s3.ref_t0),
                    side_ref_t1=(s0.ref_t1, s1.ref_t1, s2.ref_t1, s3.ref_t1),
                    side_pin_3d=(
                        s0.pin_3d_bspline,
                        s1.pin_3d_bspline,
                        s2.pin_3d_bspline,
                        s3.pin_3d_bspline,
                    ),
                    side_ref_pcurves=(
                        s0.ref_pcurve,
                        s1.ref_pcurve,
                        s2.ref_pcurve,
                        s3.ref_pcurve,
                    ),
                )
            )
        self.coons_faces = tuple(coons_records)

    def _bind_parameters(
        self, context: _ParameterCollector, /
    ) -> tuple[
        ParameterBinding | None,
        ParameterBinding | None,
        ParameterBinding | None,
        ParameterBinding | None,
        tuple[str, ...],
        tuple[tuple[ParameterBinding, ...], ...],
    ]:
        rev = self.source.source_revision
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
            for e_idx, law in zip(self.edge_indices, self.radius_laws, strict=True):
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
        return (
            d1_bind,
            d2_bind,
            ang_bind,
            setback_bind,
            tuple(edge_law_kinds),
            tuple(edge_law_bindings),
        )

    def _build_end_trim_data(self, idx: int, nv_tgt: int, /) -> _BoundEndTrimData:
        pad0, pad1 = self.edge_end_trim_pad[idx]
        total_ext = 1.0 + pad0 + pad1
        ext_guide = self.edge_end_trim_guide[idx]
        if ext_guide is None:
            raise RuntimeError("Missing extended guide curve for end-plane trim.")
        ext_t0, ext_t1 = self.edge_end_trim_guide_range[idx]
        ext_s_j = self.edge_end_trim_s[idx]
        ext_q0_j = self.edge_end_trim_q0[idx]
        if ext_s_j is None or ext_q0_j is None:
            raise RuntimeError("Missing extended samples for end-plane trim.")
        ext_s_np = np.asarray(ext_s_j, dtype=np.float64)
        ext_ep, ext_edp, ext_ed2p = _eval_guide_curve_jets(
            ext_guide, ext_t0, ext_t1, ext_s_j
        )
        ext_vk, ext_mat = _build_cubic_colloc_system(ext_s_np)

        if self.profile == "circular_g1":
            u_deg_pre, nu_pre, is_rat = 2, 3, True
        elif self.profile == "quintic_g2":
            u_deg_pre, nu_pre, is_rat = 5, 6, False
        else:
            u_deg_pre, nu_pre, is_rat = 1, 2, False

        u_knots_pre = np.asarray(
            (0.0,) * (u_deg_pre + 1) + (1.0,) * (u_deg_pre + 1), dtype=np.float64
        )
        u_params_pre = np.linspace(0.0, 1.0, nu_pre, dtype=np.float64)
        u_basis_pre = bspline_basis_matrix(u_knots_pre, u_deg_pre, nu_pre, u_params_pre)
        t_params_trim = np.linspace(0.0, 1.0, nv_tgt, dtype=np.float64)
        trim_vk, trim_mv = _build_cubic_colloc_system(t_params_trim)

        ep0, ep1 = self.edge_end_trim_planes[idx]
        ep0_o, ep0_n = _plane_origin_and_unit_normal(ep0)
        ep1_o, ep1_n = _plane_origin_and_unit_normal(ep1)

        law_i = self.radius_laws[idx]
        ext_law_us: Array | None = None
        ext_law_knots: tuple[float, ...] = ()
        ext_law_lu: PreparedFactorization | None = None
        if law_i is not None and law_i.kind in ("cubic_hermite", "bspline"):
            m_law = (
                17
                if law_i.kind == "cubic_hermite"
                else max(17, law_i.control_values.shape[0] + 6)
            )
            us_law = np.linspace(0.0, 1.0, m_law, dtype=np.float64)
            kn_law, mat_law = _build_cubic_colloc_system(us_law)
            ext_law_us = jnp.asarray(us_law, dtype=jnp.float64)
            ext_law_knots = tuple(float(k) for k in kn_law.tolist())
            ext_law_lu = _factor_dense_lu(mat_law)

        return _BoundEndTrimData(
            pad_lo=pad0,
            pad_hi=pad1,
            w0_nom=pad0 / total_ext,
            w1_nom=(1.0 + pad0) / total_ext,
            has_ep0=ep0 is not None,
            has_ep1=ep1 is not None,
            u_degree=u_deg_pre,
            nv_trim=nv_tgt,
            is_rational=is_rat,
            ext_law_knots=ext_law_knots,
            ext_s=ext_s_j,
            ext_q0=ext_q0_j,
            ext_ep=ext_ep,
            ext_edp=ext_edp,
            ext_ed2p=ext_ed2p,
            ext_v_knots=jnp.asarray(ext_vk, dtype=jnp.float64),
            ext_colloc_lu=_factor_dense_lu(ext_mat),
            trim_u_params=jnp.asarray(u_params_pre, dtype=jnp.float64),
            trim_u_knots=jnp.asarray(u_knots_pre, dtype=jnp.float64),
            trim_u_basis_lu=_factor_dense_lu(u_basis_pre),
            trim_t_params=jnp.asarray(t_params_trim, dtype=jnp.float64),
            trim_v_knots=jnp.asarray(trim_vk, dtype=jnp.float64),
            trim_mat_v_lu=_factor_dense_lu(trim_mv),
            ep0_origin=jnp.asarray(ep0_o, dtype=jnp.float64),
            ep0_normal=jnp.asarray(ep0_n, dtype=jnp.float64),
            ep1_origin=jnp.asarray(ep1_o, dtype=jnp.float64),
            ep1_normal=jnp.asarray(ep1_n, dtype=jnp.float64),
            ext_law_us=ext_law_us,
            ext_law_lu=ext_law_lu,
        )

    def _precompute_edge_systems(
        self, model: BRepModel, /
    ) -> tuple[
        list[Array],
        list[Array],
        list[Array],
        list[Array],
        list[np.ndarray],
        list[PreparedFactorization],
        list[Array],
        list[PreparedFactorization],
        list[Array],
        list[PreparedFactorization],
        list[float],
        list[int],
        list[_BoundEndTrimData | None],
    ]:
        src_g = self.source.geometry
        guide_p_list: list[Array] = []
        guide_dp_list: list[Array] = []
        guide_d2p_list: list[Array] = []
        orig_v_knots_list: list[Array] = []
        colloc_mat_np_list: list[np.ndarray] = []
        colloc_lu_list: list[PreparedFactorization] = []
        orig_grev_mat_list: list[Array] = []
        orig_grev_lu_list: list[PreparedFactorization] = []
        target_grev_list: list[Array] = []
        target_lu_list: list[PreparedFactorization] = []
        edge_lengths: list[float] = []
        edge_ribbon_u_degrees: list[int] = []
        end_trim_list: list[_BoundEndTrimData | None] = []

        for idx, e_idx in enumerate(self.edge_indices):
            s_arr = np.asarray(self.edge_station_s[idx], dtype=np.float64)
            e_crv = src_g.curves[src_g.edge_curves[e_idx]]
            t0, t1 = (
                float(v) for v in np.asarray(src_g.edge_ranges[e_idx], dtype=np.float64)
            )
            edge_lengths.append(_edge_arc_length(e_crv, t0, t1))

            s_j = jnp.asarray(s_arr, dtype=jnp.float64)
            gp, gdp, gd2p = _eval_guide_curve_jets(e_crv, t0, t1, s_j)
            guide_p_list.append(gp)
            guide_dp_list.append(gdp)
            guide_d2p_list.append(gd2p)

            orig_vk, mat_orig = _build_cubic_colloc_system(s_arr)
            colloc_mat_np_list.append(mat_orig)
            colloc_lu_list.append(_factor_dense_lu(mat_orig))

            ref_rib = model.patches[self.edge_ribbon_faces[idx]]
            if not isinstance(ref_rib, BSplineSurfacePatch):
                raise RuntimeError(
                    "Rolling-ball ribbon lost its BSplineSurfacePatch carrier."
                )
            edge_ribbon_u_degrees.append(ref_rib.u_degree)
            tgt_vk = np.asarray(ref_rib.v_knots, dtype=np.float64)
            nv_tgt = ref_rib.control_points.shape[1]
            grev_tgt, mat_tgt = _greville_and_basis_matrix(tgt_vk, 3, nv_tgt)
            target_grev_list.append(jnp.asarray(grev_tgt, dtype=jnp.float64))
            target_lu_list.append(_factor_dense_lu(mat_tgt))

            if (
                self.edge_end_trim_active[idx]
                and self.edge_end_trim_guide[idx] is not None
                and self.edge_end_trim_s[idx] is not None
                and self.edge_end_trim_q0[idx] is not None
            ):
                trim_data = self._build_end_trim_data(idx, nv_tgt)
                end_trim_list.append(trim_data)
                trim_vk_np = np.asarray(trim_data.trim_v_knots, dtype=np.float64)
                orig_v_knots_list.append(trim_data.trim_v_knots)
                _, gmat = _greville_and_basis_matrix(trim_vk_np, 3, nv_tgt)
                orig_grev_mat_list.append(jnp.asarray(gmat, dtype=jnp.float64))
                orig_grev_lu_list.append(_factor_dense_lu(gmat))
            else:
                end_trim_list.append(None)
                orig_v_knots_list.append(jnp.asarray(orig_vk, dtype=jnp.float64))
                _, gmat = _greville_and_basis_matrix(orig_vk, 3, s_arr.shape[0])
                orig_grev_mat_list.append(jnp.asarray(gmat, dtype=jnp.float64))
                orig_grev_lu_list.append(_factor_dense_lu(gmat))

        return (
            guide_p_list,
            guide_dp_list,
            guide_d2p_list,
            orig_v_knots_list,
            colloc_mat_np_list,
            colloc_lu_list,
            orig_grev_mat_list,
            orig_grev_lu_list,
            target_grev_list,
            target_lu_list,
            edge_lengths,
            edge_ribbon_u_degrees,
            end_trim_list,
        )

    def _precompute_corner_seeds(
        self, colloc_mat_np_list: list[np.ndarray], edge_to_slot: dict[int, int], /
    ) -> tuple[list[Array], list[Array]]:
        src_g = self.source.geometry
        corner_hit_seeds: list[Array] = []
        corner_div_q_uvs: list[Array] = []
        for c_i, v_idx in enumerate(self.corner_vertices):
            ccw_e = self.corner_ccw_edges[c_i]
            ccw_f = self.corner_ccw_faces[c_i]
            away_c = self.corner_edge_away[c_i]
            div_c = (
                self.corner_face_diverging[c_i]
                if c_i < len(self.corner_face_diverging)
                and len(self.corner_face_diverging[c_i]) == len(ccw_e)
                else (False,) * len(ccw_e)
            )
            n_c = len(ccw_e)
            rails_after: list[BSplineCurve] = []
            rails_before: list[BSplineCurve] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                q0_np = np.asarray(self.edge_station_q0[slot], dtype=np.float64)
                amat = colloc_mat_np_list[slot]
                vk = _build_cubic_colloc_system(
                    np.asarray(self.edge_station_s[slot], dtype=np.float64)
                )[0]
                ones = np.ones((q0_np.shape[0],), dtype=np.float64)
                uv_ctrl = np.linalg.solve(amat, q0_np)
                r1p = BSplineCurve(uv_ctrl[:, :2], ones, vk, 3)
                r2p = BSplineCurve(uv_ctrl[:, 2:], ones, vk, 3)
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
            div_uvs_c = np.zeros((n_c, 2), dtype=np.float64)
            v_pt = np.asarray(src_g.vertex_points[v_idx], dtype=np.float64)
            for k in range(n_c):
                kp1 = (k + 1) % n_c
                if div_c[k]:
                    f_patch = self.source.patches[ccw_f[k]]
                    f_dom = np.asarray(
                        self.source.parameter_bounds[ccw_f[k]], dtype=np.float64
                    )
                    div_uvs_c[k] = _project_point_to_patch(f_patch, v_pt, f_dom, None)
                    seeds_c[k, 0] = 0.0
                    seeds_c[k, 1] = 0.0
                else:
                    hit = _intersect_2d_bsplines(
                        rails_after[k], rails_before[kp1], 0.2, 0.2
                    )
                    if hit is None:
                        raise ValueError(
                            f"Failed to seed corner rail intersection at vertex {v_idx}."
                        )
                    seeds_c[k, 0] = hit[0]
                    seeds_c[k, 1] = hit[1]
                    div_uvs_c[k] = hit[2]
            corner_hit_seeds.append(jnp.asarray(seeds_c, dtype=jnp.float64))
            corner_div_q_uvs.append(jnp.asarray(div_uvs_c, dtype=jnp.float64))
        return corner_hit_seeds, corner_div_q_uvs

    def _precompute_coons_faces(
        self, model: BRepModel, edge_to_slot: dict[int, int], /
    ) -> tuple[list[_BoundCoonsFaceData], set[int]]:
        src_g = self.source.geometry
        bound_coons: list[_BoundCoonsFaceData] = []
        coons_ref_faces: set[int] = set()
        for cf in self.coons_faces:
            ref_p = model.patches[cf.ref_face]
            if not isinstance(ref_p, BSplineSurfacePatch):
                raise RuntimeError(
                    "Coons support face lost its BSplineSurfacePatch carrier."
                )
            coons_ref_faces.add(cf.ref_face)
            ref_uk = np.asarray(ref_p.u_knots, dtype=np.float64)
            ref_vk = np.asarray(ref_p.v_knots, dtype=np.float64)
            ns_c = ref_p.control_points.shape[0]
            nt_c = ref_p.control_points.shape[1]
            s_kn_unflip = (1.0 - ref_uk[::-1]) if cf.s_flipped else ref_uk
            s_kn_unit = _normalize_knots_unit(s_kn_unflip, 3, ns_c)
            t_kn_unit = _normalize_knots_unit(ref_vk, 3, nt_c)
            s_params, mat_s = _greville_and_basis_matrix(s_kn_unit, 3, ns_c)
            t_params, mat_t = _greville_and_basis_matrix(t_kn_unit, 3, nt_c)

            slots_c: list[int] = []
            is_lin_c: list[bool] = []
            t_st_c: list[float] = []
            t_en_c: list[float] = []
            uv_st_c: list[Array] = []
            uv_en_c: list[Array] = []
            ref_mats: list[Array | None] = []
            for k in range(4):
                kind_k = cf.side_kinds[k]
                rev_k = cf.side_reversed[k]
                t0_k, t1_k = cf.side_ref_t0[k], cf.side_ref_t1[k]
                ts_k = t1_k if rev_k else t0_k
                te_k = t0_k if rev_k else t1_k
                t_st_c.append(ts_k)
                t_en_c.append(te_k)
                rpc = cf.side_ref_pcurves[k]
                uv_st_c.append(
                    jnp.asarray(
                        rpc.evaluate(jnp.asarray(ts_k, dtype=jnp.float64)),
                        dtype=jnp.float64,
                    )
                )
                uv_en_c.append(
                    jnp.asarray(
                        rpc.evaluate(jnp.asarray(te_k, dtype=jnp.float64)),
                        dtype=jnp.float64,
                    )
                )
                if kind_k == "rail":
                    slot_k = edge_to_slot[cf.side_edge_indices[k]]
                    slots_c.append(slot_k)
                    is_lin_c.append(False)
                    if cf.side_pin_3d[k]:
                        rib_p = model.patches[self.edge_ribbon_faces[slot_k]]
                        if not isinstance(rib_p, BSplineSurfacePatch):
                            raise RuntimeError("Ribbon carrier mismatch for Coons pin.")
                        rib_vk = np.asarray(rib_p.v_knots, dtype=np.float64)
                        rib_vk_unit = _normalize_knots_unit(
                            rib_vk, 3, rib_p.control_points.shape[1]
                        )
                        if rev_k:
                            rib_vk_unit = 1.0 - rib_vk_unit[::-1]
                        axis_kn = s_kn_unit if k in (0, 2) else t_kn_unit
                        m_ref = _knot_refinement_matrix(rib_vk_unit, axis_kn, 3)
                        ref_mats.append(jnp.asarray(m_ref, dtype=jnp.float64))
                    else:
                        ref_mats.append(None)
                else:
                    slots_c.append(-1)
                    src_pc_k = src_g.pcurves[cf.side_src_coedges[k]]
                    is_lin_c.append(isinstance(src_pc_k, (LineCurve, ExactLineCurve)))
                    ref_mats.append(None)

            bound_coons.append(
                _BoundCoonsFaceData(
                    src_face=cf.src_face,
                    ref_face=cf.ref_face,
                    s_flipped=cf.s_flipped,
                    side_kinds=cf.side_kinds,
                    side_slots=(slots_c[0], slots_c[1], slots_c[2], slots_c[3]),
                    side_rail_sides=cf.side_rail_sides,
                    side_src_coedges=cf.side_src_coedges,
                    side_reversed=cf.side_reversed,
                    side_is_linear=(is_lin_c[0], is_lin_c[1], is_lin_c[2], is_lin_c[3]),
                    side_t_start_ref=(t_st_c[0], t_st_c[1], t_st_c[2], t_st_c[3]),
                    side_t_end_ref=(t_en_c[0], t_en_c[1], t_en_c[2], t_en_c[3]),
                    s_params=jnp.asarray(s_params, dtype=jnp.float64),
                    t_params=jnp.asarray(t_params, dtype=jnp.float64),
                    mat_s_lu=_factor_dense_lu(mat_s),
                    mat_t_lu=_factor_dense_lu(mat_t),
                    side_ref_uv_start=(uv_st_c[0], uv_st_c[1], uv_st_c[2], uv_st_c[3]),
                    side_ref_uv_end=(uv_en_c[0], uv_en_c[1], uv_en_c[2], uv_en_c[3]),
                    side_refine_mat=(
                        ref_mats[0],
                        ref_mats[1],
                        ref_mats[2],
                        ref_mats[3],
                    ),
                )
            )
        return bound_coons, coons_ref_faces

    def _precompute_edge_and_pcurve_systems(
        self, model: BRepModel, coons_ref_faces: set[int], /
    ) -> tuple[
        tuple[tuple[float, float], ...],
        list[Array | None],
        list[PreparedFactorization | None],
        list[tuple[int, tuple[_BoundNonPlanarPCurveData, ...]]],
    ]:
        orig_g = model.geometry
        edge_ranges_static = tuple(
            (float(r[0]), float(r[1]))
            for r in np.asarray(orig_g.edge_ranges, dtype=np.float64)
        )
        edge_bspline_grev: list[Array | None] = []
        edge_bspline_lu: list[PreparedFactorization | None] = []
        for c_idx in orig_g.edge_curves:
            if c_idx >= 0 and isinstance(orig_g.curves[c_idx], BSplineCurve):
                sc = orig_g.curves[c_idx]
                if not isinstance(sc, BSplineCurve):
                    raise RuntimeError("Expected BSplineCurve.")
                kn_np = np.asarray(sc.knots, dtype=np.float64)
                grev_c, mat_c = _greville_and_basis_matrix(
                    kn_np, sc.degree, sc.control_points.shape[0]
                )
                edge_bspline_grev.append(jnp.asarray(grev_c, dtype=jnp.float64))
                edge_bspline_lu.append(_factor_dense_lu(mat_c))
            else:
                edge_bspline_grev.append(None)
                edge_bspline_lu.append(None)

        realized_face_set = (
            set(self.edge_ribbon_faces)
            | {f for tup in self.corner_patch_faces for f in tup}
            | coons_ref_faces
        )
        identity_lu_2 = _factor_dense_lu(np.eye(2, dtype=np.float64))
        non_planar_pcurves_by_face: list[
            tuple[int, tuple[_BoundNonPlanarPCurveData, ...]]
        ] = []
        for f_i, patch in enumerate(model.patches):
            if f_i in realized_face_set or isinstance(patch, PlanePatch):
                continue
            entries: list[_BoundNonPlanarPCurveData] = []
            for loop in orig_g.face_loops[f_i]:
                for ce in loop:
                    e_i = orig_g.coedge_edges[ce]
                    orig_pc = orig_g.pcurves[ce]
                    if isinstance(orig_pc, BSplineCurve):
                        kn_pc = np.asarray(orig_pc.knots, dtype=np.float64)
                        grev_pc, mat_pc = _greville_and_basis_matrix(
                            kn_pc, orig_pc.degree, orig_pc.control_points.shape[0]
                        )
                        uv_ref_pc = jax.vmap(orig_pc.evaluate)(
                            jnp.asarray(grev_pc, dtype=jnp.float64)
                        )
                        entries.append(
                            _BoundNonPlanarPCurveData(
                                coedge_index=ce,
                                edge_index=e_i,
                                kind="bspline",
                                grev=jnp.asarray(grev_pc, dtype=jnp.float64),
                                mat_lu=_factor_dense_lu(mat_pc),
                                uv_ref=uv_ref_pc,
                            )
                        )
                    elif isinstance(orig_pc, (LineCurve, ExactLineCurve)):
                        t0_e, t1_e = edge_ranges_static[e_i]
                        ts_e = jnp.asarray((t0_e, t1_e), dtype=jnp.float64)
                        uv_ref_e = jax.vmap(orig_pc.evaluate)(ts_e)
                        entries.append(
                            _BoundNonPlanarPCurveData(
                                coedge_index=ce,
                                edge_index=e_i,
                                kind="line",
                                grev=ts_e,
                                mat_lu=identity_lu_2,
                                uv_ref=uv_ref_e,
                            )
                        )
            if entries:
                non_planar_pcurves_by_face.append((f_i, tuple(entries)))
        return (
            edge_ranges_static,
            edge_bspline_grev,
            edge_bspline_lu,
            non_planar_pcurves_by_face,
        )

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
        orig_g = model.geometry
        (
            d1_bind,
            d2_bind,
            ang_bind,
            setback_bind,
            edge_law_kinds,
            edge_law_bindings,
        ) = self._bind_parameters(context)
        (
            guide_p_list,
            guide_dp_list,
            guide_d2p_list,
            orig_v_knots_list,
            colloc_mat_np_list,
            colloc_lu_list,
            orig_grev_mat_list,
            orig_grev_lu_list,
            target_grev_list,
            target_lu_list,
            edge_lengths,
            edge_ribbon_u_degrees,
            end_trim_list,
        ) = self._precompute_edge_systems(model)

        edge_to_slot = {e_idx: slot for slot, e_idx in enumerate(self.edge_indices)}
        corner_hit_seeds, corner_div_q_uvs = self._precompute_corner_seeds(
            colloc_mat_np_list, edge_to_slot
        )
        bound_coons, coons_ref_faces = self._precompute_coons_faces(model, edge_to_slot)
        (
            edge_ranges_static,
            edge_bspline_grev,
            edge_bspline_lu,
            non_planar_pcurves_by_face,
        ) = self._precompute_edge_and_pcurve_systems(model, coons_ref_faces)

        src_orientations = tuple(
            float(v) for v in np.asarray(self.source.orientation, dtype=np.float64)
        )
        ref_patch_domains = tuple(
            p.parameter_domain if isinstance(p, BSplineSurfacePatch) else None
            for p in model.patches
        )
        ref_curve_domains = tuple(
            c.parameter_domain if isinstance(c, BSplineCurve) else None
            for c in orig_g.curves
        )
        ref_pcurve_domains = tuple(
            pc.parameter_domain if isinstance(pc, BSplineCurve) else None
            for pc in orig_g.pcurves
        )

        return _BoundRollingBallBlendParameterMap(
            source=self.source,
            model=model,
            profile=self.profile,
            corner_strategy=self.corner_strategy,
            src_orientations=src_orientations,
            ref_patch_domains=ref_patch_domains,
            ref_curve_domains=ref_curve_domains,
            ref_pcurve_domains=ref_pcurve_domains,
            edge_indices=self.edge_indices,
            edge_f_left=self.edge_f_left,
            edge_f_right=self.edge_f_right,
            edge_signs=self.edge_signs,
            edge_ribbon_faces=self.edge_ribbon_faces,
            edge_quartic=self.edge_quartic,
            edge_ribbon_u_degrees=tuple(edge_ribbon_u_degrees),
            edge_u_flipped=self.edge_u_flipped,
            edge_lengths=tuple(edge_lengths),
            edge_law_kinds=edge_law_kinds,
            edge_law_bindings=edge_law_bindings,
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
            colloc_lu=tuple(colloc_lu_list),
            orig_grev_mat=tuple(orig_grev_mat_list),
            orig_grev_lu=tuple(orig_grev_lu_list),
            target_greville=tuple(target_grev_list),
            target_lu=tuple(target_lu_list),
            edge_end_trims=tuple(end_trim_list),
            corner_vertices=self.corner_vertices,
            corner_ccw_edges=self.corner_ccw_edges,
            corner_ccw_faces=self.corner_ccw_faces,
            corner_edge_away=self.corner_edge_away,
            corner_patch_faces=self.corner_patch_faces,
            corner_face_diverging=self.corner_face_diverging,
            corner_hit_seeds=tuple(corner_hit_seeds),
            corner_div_q_uvs=tuple(corner_div_q_uvs),
            coons_faces=tuple(bound_coons),
            edge_ranges_static=edge_ranges_static,
            edge_bspline_grev=tuple(edge_bspline_grev),
            edge_bspline_lu=tuple(edge_bspline_lu),
            non_planar_face_ids=tuple(fi for fi, _ in non_planar_pcurves_by_face),
            non_planar_pcurves=tuple(ent for _, ent in non_planar_pcurves_by_face),
        )


def _downsample_quintic_deriv_to_cubic(dc_dv: Array, /) -> Array:
    """Project a degree-5 Bernstein cross-derivative onto degree-3 fixing endpoints."""
    ts6 = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    b5 = jnp.asarray(
        [
            [
                math.comb(5, i) * (float(t) ** i) * ((1.0 - float(t)) ** (5 - i))
                for i in range(6)
            ]
            for t in ts6
        ],
        dtype=jnp.float64,
    )
    b3 = jnp.asarray(
        [
            [
                math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                for i in range(4)
            ]
            for t in ts6
        ],
        dtype=jnp.float64,
    )
    vals = b5 @ dc_dv
    rhs = vals - (b3[:, 0:1] * dc_dv[0] + b3[:, 3:4] * dc_dv[-1])
    b_mid = b3[:, 1:3]
    mid_sol = solve_small_linear(_SMALL_PLAN_2, b_mid.T @ b_mid, b_mid.T @ rhs).value
    return jnp.stack((dc_dv[0], mid_sol[0], mid_sol[1], dc_dv[-1]), axis=0)


def _corner_face_gap_boundary(
    face_patch: AbstractSurfacePatch,
    f_or: float,
    uv_ctrl: Array,
    use_outer_g2: bool,
    /,
) -> tuple[Array, Array, Array | None]:
    """Compute cubic boundary, cross-derivative, and optional G2 ribbon on a corner face."""
    if isinstance(face_patch, PlanePatch):
        g_ctrl = (
            face_patch.origin[None, :]
            + uv_ctrl[:, 0:1] * face_patch.first_axis[None, :]
            + uv_ctrl[:, 1:2] * face_patch.second_axis[None, :]
        )
        n_raw = jnp.cross(face_patch.first_axis, face_patch.second_axis)
        n_out = f_or * n_raw / _safe_norm(n_raw)
        dg_ctrl = 3.0 * (g_ctrl[1:] - g_ctrl[:-1])
        tg_ctrl = jnp.cross(dg_ctrl, n_out[None, :])
        k_ctrl = jnp.zeros((4, 3), dtype=jnp.float64) if use_outer_g2 else None
        return g_ctrl, tg_ctrl, k_ctrl

    p0, du0, dv0 = _jax_surface_val_and_partials(face_patch, uv_ctrl[0])
    p3, du3, dv3 = _jax_surface_val_and_partials(face_patch, uv_ctrl[3])
    duv0 = 3.0 * (uv_ctrl[1] - uv_ctrl[0])
    duv3 = 3.0 * (uv_ctrl[3] - uv_ctrl[2])
    dp0 = duv0[0] * du0 + duv0[1] * dv0
    dp3 = duv3[0] * du3 + duv3[1] * dv3
    g_ctrl = jnp.stack((p0, p0 + dp0 / 3.0, p3 - dp3 / 3.0, p3), axis=0)
    ts4 = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
    b3_m = jnp.asarray(
        [
            [
                math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                for i in range(4)
            ]
            for t in ts4
        ],
        dtype=jnp.float64,
    )
    b2_m = jnp.asarray(
        [
            [
                math.comb(2, i) * (float(t) ** i) * ((1.0 - float(t)) ** (2 - i))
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
        lambda uv_pt: f_or * _jax_surface_point_and_normal(face_patch, uv_pt)[1]
    )(uv_samp)
    tg_ctrl = solve_small_linear(_SMALL_PLAN_4, b3_m, jnp.cross(t_samp, n_samp)).value
    k_ctrl: Array | None = None
    if use_outer_g2:
        dir_samp = b3_m @ tg_ctrl
        k_samp = jax.vmap(
            lambda uv_pt, d3: _jax_surface_second_directional_deriv(face_patch, uv_pt, d3)
        )(uv_samp, dir_samp)
        k_ctrl = solve_small_linear(_SMALL_PLAN_4, b3_m, k_samp).value
    return g_ctrl, tg_ctrl, k_ctrl


@final
class _BoundRollingBallBlendParameterMap(AbstractBoundBRepParameterMap):
    source: BRepModel
    model: BRepModel
    profile: BlendProfileMode = eqx.field(static=True)
    corner_strategy: CornerBlendStrategy = eqx.field(static=True)
    src_orientations: tuple[float, ...] = eqx.field(static=True)
    ref_patch_domains: tuple[
        tuple[tuple[float, float], tuple[float, float]] | None, ...
    ] = eqx.field(static=True)
    ref_curve_domains: tuple[tuple[float, float] | None, ...] = eqx.field(static=True)
    ref_pcurve_domains: tuple[tuple[float, float] | None, ...] = eqx.field(static=True)
    edge_indices: tuple[int, ...] = eqx.field(static=True)
    edge_f_left: tuple[int, ...] = eqx.field(static=True)
    edge_f_right: tuple[int, ...] = eqx.field(static=True)
    edge_signs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_ribbon_faces: tuple[int, ...] = eqx.field(static=True)
    edge_quartic: tuple[bool, ...] = eqx.field(static=True)
    edge_ribbon_u_degrees: tuple[int, ...] = eqx.field(static=True)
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
    colloc_lu: tuple[PreparedFactorization, ...]
    orig_grev_mat: tuple[Array, ...]
    orig_grev_lu: tuple[PreparedFactorization, ...]
    target_greville: tuple[Array, ...]
    target_lu: tuple[PreparedFactorization, ...]
    edge_end_trims: tuple[_BoundEndTrimData | None, ...]
    corner_vertices: tuple[int, ...] = eqx.field(static=True)
    corner_ccw_edges: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_ccw_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_edge_away: tuple[tuple[bool, ...], ...] = eqx.field(static=True)
    corner_patch_faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    corner_face_diverging: tuple[tuple[bool, ...], ...] = eqx.field(static=True)
    corner_hit_seeds: tuple[Array, ...]
    corner_div_q_uvs: tuple[Array, ...]
    coons_faces: tuple[_BoundCoonsFaceData, ...]
    edge_ranges_static: tuple[tuple[float, float], ...] = eqx.field(static=True)
    edge_bspline_grev: tuple[Array | None, ...]
    edge_bspline_lu: tuple[PreparedFactorization | None, ...]
    non_planar_face_ids: tuple[int, ...] = eqx.field(static=True)
    non_planar_pcurves: tuple[tuple[_BoundNonPlanarPCurveData, ...], ...]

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

    def _read_chamfer_distances(
        self, state: DesignState, is_chamfer: bool, /
    ) -> tuple[Array | None, Array | None]:
        if not is_chamfer:
            return None, None
        if self.d1_binding is None:
            raise RuntimeError("Chamfer parameter map missing d1 binding.")
        d1_val = self.d1_binding.read(state)
        if self.profile == "chamfer_two_distance":
            if self.d2_binding is None:
                raise RuntimeError("Two-distance chamfer map missing d2 binding.")
            return d1_val, self.d2_binding.read(state)
        if self.angle_binding is None:
            raise RuntimeError("Distance-angle chamfer map missing angle binding.")
        return d1_val, d1_val * jnp.tan(self.angle_binding.read(state))

    def _solve_and_loft_edge(
        self,
        slot: int,
        is_chamfer: bool,
        d1_val: Array | None,
        d2_val: Array | None,
        law: BlendRadiusLaw | None,
        s_arr: Array,
        q0_arr: Array,
        ep: Array,
        edp: Array,
        ed2p: Array,
        colloc_lu: PreparedFactorization,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        surf1 = self.source.patches[self.edge_f_left[slot]]
        surf2 = self.source.patches[self.edge_f_right[slot]]
        s1, s2 = float(self.edge_signs[slot][0]), float(self.edge_signs[slot][1])
        if is_chamfer and d1_val is not None and d2_val is not None:
            uv1_s, uv2_s, cross_pts, cross_w = jax.vmap(
                lambda p_e, dp_e, q_e: _jax_solve_chamfer_station(
                    surf1, surf2, d1_val, d2_val, p_e, dp_e, q_e
                )
            )(ep, edp, q0_arr)
        else:
            if law is None:
                raise RuntimeError("Rolling-ball edge realization requires a radius law.")
            r_s = law.evaluate(s_arr)
            dr_s = law.derivative(s_arr)
            uv1_s, uv2_s, cross_pts, cross_w = jax.vmap(
                lambda rv, drv, p_e, dp_e, d2p_e, q_e: _jax_solve_rb_station(
                    surf1,
                    surf2,
                    s1,
                    s2,
                    self.profile,
                    rv,
                    drv,
                    p_e,
                    dp_e,
                    d2p_e,
                    q_e,
                )
            )(r_s, dr_s, ep, edp, ed2p, q0_arr)
        return _jax_loft_stations(cross_pts, cross_w, uv1_s, uv2_s, colloc_lu)

    def _realize_untrimmed_ribbons(
        self,
        state: DesignState,
        is_chamfer: bool,
        d1_val: Array | None,
        d2_val: Array | None,
        /,
    ) -> tuple[
        list[Array], list[Array], list[Array], list[Array], list[BlendRadiusLaw | None]
    ]:
        untrimmed_ctrl: list[Array] = []
        untrimmed_w: list[Array] = []
        untrimmed_r1_uv: list[Array] = []
        untrimmed_r2_uv: list[Array] = []
        laws_read: list[BlendRadiusLaw | None] = []

        for slot in range(len(self.edge_indices)):
            law = None if is_chamfer else self._read_law(slot, state)
            laws_read.append(law)
            trim_data = self.edge_end_trims[slot]
            if trim_data is not None:
                ext_law = (
                    None
                    if law is None
                    else _jax_extend_radius_law(
                        law,
                        trim_data.pad_lo,
                        trim_data.pad_hi,
                        trim_data.ext_law_us,
                        trim_data.ext_law_knots,
                        trim_data.ext_law_lu,
                    )
                )
                ext_ctrl, ext_w, ext_r1_uv, ext_r2_uv = self._solve_and_loft_edge(
                    slot,
                    is_chamfer,
                    d1_val,
                    d2_val,
                    ext_law,
                    trim_data.ext_s,
                    trim_data.ext_q0,
                    trim_data.ext_ep,
                    trim_data.ext_edp,
                    trim_data.ext_ed2p,
                    trim_data.ext_colloc_lu,
                )
                ctrl, w_ctrl, r1_uv_c, r2_uv_c = _jax_refit_trimmed_ribbon_to_planes(
                    ext_ctrl,
                    ext_w,
                    ext_r1_uv,
                    ext_r2_uv,
                    self.source.patches[self.edge_f_left[slot]],
                    self.source.patches[self.edge_f_right[slot]],
                    trim_data,
                )
            else:
                ctrl, w_ctrl, r1_uv_c, r2_uv_c = self._solve_and_loft_edge(
                    slot,
                    is_chamfer,
                    d1_val,
                    d2_val,
                    law,
                    self.edge_station_s[slot],
                    self.edge_station_q0[slot],
                    self.guide_p[slot],
                    self.guide_dp[slot],
                    self.guide_d2p[slot],
                    self.colloc_lu[slot],
                )
            if self.edge_quartic[slot] and self.profile == "circular_g1":
                if self.edge_ribbon_u_degrees[slot] == 5:
                    ctrl, w_ctrl = _jax_convert_ribbon_to_quintic(
                        ctrl, w_ctrl, self.orig_grev_mat[slot], self.orig_grev_lu[slot]
                    )
                else:
                    ctrl, w_ctrl = _jax_convert_ribbon_to_quartic(
                        ctrl, w_ctrl, self.orig_grev_mat[slot], self.orig_grev_lu[slot]
                    )
            untrimmed_ctrl.append(ctrl)
            untrimmed_w.append(w_ctrl)
            untrimmed_r1_uv.append(r1_uv_c)
            untrimmed_r2_uv.append(r2_uv_c)

        return untrimmed_ctrl, untrimmed_w, untrimmed_r1_uv, untrimmed_r2_uv, laws_read

    def _realize_corner_caps(
        self,
        state: DesignState,
        patches: list[AbstractSurfacePatch],
        untrimmed_ctrl: list[Array],
        untrimmed_w: list[Array],
        untrimmed_r1_uv: list[Array],
        untrimmed_r2_uv: list[Array],
        laws_read: list[BlendRadiusLaw | None],
        d1_val: Array | None,
        d2_val: Array | None,
        /,
    ) -> tuple[list[Array], list[Array]]:
        edge_to_slot = {e_idx: slot for slot, e_idx in enumerate(self.edge_indices)}
        s_trim_lo = [jnp.asarray(0.0, dtype=jnp.float64) for _ in self.edge_indices]
        s_trim_hi = [jnp.asarray(1.0, dtype=jnp.float64) for _ in self.edge_indices]
        sb_scale = (
            self.setback_binding.read(state)
            if self.setback_binding is not None
            else jnp.asarray(1.0, dtype=jnp.float64)
        )
        corner_set = frozenset(self.corner_vertices)
        use_outer_g2 = (
            self.corner_strategy == "setback_biquintic_g2"
            and self.profile == "quintic_g2"
        )
        cap_knots = jnp.asarray((0.0,) * 6 + (1.0,) * 6, dtype=jnp.float64)
        cap_w = jnp.ones((6, 6), dtype=jnp.float64)

        for c_i, _ in enumerate(self.corner_vertices):
            ccw_e = self.corner_ccw_edges[c_i]
            ccw_f = self.corner_ccw_faces[c_i]
            away_c = self.corner_edge_away[c_i]
            div_c = (
                self.corner_face_diverging[c_i]
                if c_i < len(self.corner_face_diverging)
                and len(self.corner_face_diverging[c_i]) == len(ccw_e)
                else (False,) * len(ccw_e)
            )
            n_c = len(ccw_e)
            seeds_c = self.corner_hit_seeds[c_i]
            div_uvs_c = self.corner_div_q_uvs[c_i]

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
                    ca, cb, vk_use = ca[::-1], cb[::-1], 1.0 - vk[::-1]
                else:
                    vk_use = vk
                rails_after.append((ca, vk_use))
                rails_before.append((cb, vk_use))

            s_left_hit = [jnp.asarray(0.0, dtype=jnp.float64)] * n_c
            s_right_hit = [jnp.asarray(0.0, dtype=jnp.float64)] * n_c
            q_uvs: list[Array] = []
            for k in range(n_c):
                kp1 = (k + 1) % n_c
                if div_c[k]:
                    s_right_hit[k] = jnp.asarray(0.0, dtype=jnp.float64)
                    s_left_hit[kp1] = jnp.asarray(0.0, dtype=jnp.float64)
                    q_uvs.append(div_uvs_c[k])
                else:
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

            # Smooth setback parameter s_k* matching _build_corner_cap_for_vertex.
            s_stars: list[Array] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                sl, sr = s_left_hit[k], s_right_hit[k]
                v0_e, v1_e = self.source.geometry.edge_vertices[e_idx]
                far_v = v1_e if away_c[k] else v0_e
                s_max = 0.45 if far_v in corner_set else 0.78
                law_k = laws_read[slot]
                if law_k is not None:
                    r_loc = law_k.evaluate(
                        jnp.asarray(0.0 if away_c[k] else 1.0, dtype=jnp.float64)
                    )
                elif d1_val is not None and d2_val is not None:
                    r_loc = _smooth_max_jax(d1_val, d2_val, 0.05 * (d1_val + d2_val))
                else:
                    r_loc = jnp.asarray(0.1, dtype=jnp.float64)
                margin_raw = sb_scale * (
                    0.45 * r_loc / max(1.0e-12, self.edge_lengths[slot])
                )
                tau_s = jnp.maximum(
                    jnp.asarray(1.0e-5, dtype=jnp.float64), 0.15 * margin_raw
                )
                s_min = _smooth_max_jax(sl, sr, tau_s)
                avail = jnp.asarray(s_max, dtype=jnp.float64) - s_min
                tau_m = jnp.maximum(jnp.asarray(1.0e-6, dtype=jnp.float64), 0.005 * avail)
                margin = _smooth_min_jax(margin_raw, 0.55 * avail, tau_m)
                margin = _smooth_max_jax(margin, 1.0e-3 * avail, 0.01 * tau_m)
                s_star = s_min + margin
                s_stars.append(s_star)
                if away_c[k]:
                    s_trim_lo[slot] = s_star
                else:
                    s_trim_hi[slot] = 1.0 - s_star

            raw_b: list[Array] = []
            raw_t: list[Array] = []
            raw_k: list[Array] = []
            for k, e_idx in enumerate(ccw_e):
                slot = edge_to_slot[e_idx]
                v_eval = s_stars[k] if away_c[k] else (1.0 - s_stars[k])
                v_dir = 1.0 if away_c[k] else -1.0
                c_u, dc_dv, d2c_dv2 = _jax_eval_ribbon_at_v(
                    untrimmed_ctrl[slot],
                    untrimmed_w[slot],
                    self.orig_v_knots[slot],
                    3,
                    v_eval,
                )
                dc_dv = v_dir * dc_dv
                f_before = ccw_f[(k - 1) % n_c]
                if self.edge_f_left[slot] != f_before:
                    c_u, dc_dv, d2c_dv2 = c_u[::-1], dc_dv[::-1], d2c_dv2[::-1]
                if dc_dv.shape[0] - 1 > 4:
                    dc_dv = _downsample_quintic_deriv_to_cubic(dc_dv)
                raw_b.append(c_u)
                raw_t.append(dc_dv)
                if use_outer_g2:
                    raw_k.append(d2c_dv2)

                kp1 = (k + 1) % n_c
                uv_b, duv_b = _jax_eval_bspline_curve_and_deriv(
                    rails_after[k][0], rails_after[k][1], 3, s_stars[k]
                )
                uv_a, duv_a = _jax_eval_bspline_curve_and_deriv(
                    rails_before[kp1][0], rails_before[kp1][1], 3, s_stars[kp1]
                )
                t_start_uv, t_end_uv = -duv_b, duv_a
                det_t = t_start_uv[0] * t_end_uv[1] - t_start_uv[1] * t_end_uv[0]
                rhs_t = uv_a - uv_b
                det_safe = jnp.where(jnp.abs(det_t) > 1.0e-12, det_t, 1.0)
                a_s = (rhs_t[0] * t_end_uv[1] - rhs_t[1] * t_end_uv[0]) / det_safe
                b_s = (t_start_uv[0] * rhs_t[1] - t_start_uv[1] * rhs_t[0]) / det_safe
                cand = uv_b + a_s * t_start_uv
                chord_uv = _safe_norm(rhs_t)
                dist_uv = _safe_norm(cand - q_uvs[k])
                use_cand = (
                    (jnp.abs(det_t) > 1.0e-12)
                    & (a_s > 0.0)
                    & (b_s > 0.0)
                    & (dist_uv < 2.0 * jnp.maximum(1.0e-6, chord_uv))
                )
                uv_c = jnp.where(use_cand, cand, q_uvs[k])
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
                g_ctrl, tg_ctrl, k_ctrl = _corner_face_gap_boundary(
                    self.source.patches[ccw_f[k]],
                    self.src_orientations[ccw_f[k]],
                    uv_ctrl,
                    use_outer_g2,
                )
                raw_b.append(g_ctrl)
                raw_t.append(tg_ctrl)
                if k_ctrl is not None:
                    raw_k.append(k_ctrl)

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
            k_arr: Array | None = None
            if use_outer_g2 and raw_k:
                max_k_deg = max(kv.shape[0] - 1 for kv in raw_k)
                k_arr = jnp.stack(
                    [
                        _bernstein_elevation_jax(kv.shape[0] - 1, max_k_deg) @ kv
                        for kv in raw_k
                    ],
                    axis=0,
                )
            cont: ExtraordinaryCornerContinuity = (
                "G2" if self.corner_strategy == "setback_biquintic_g2" else "G1"
            )
            cap_res = synthesize_extraordinary_corner_cap(
                b_arr, t_arr, second_cross_derivatives=k_arr, continuity=cont
            )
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
        return s_trim_lo, s_trim_hi

    def _realize_trimmed_ribbons(
        self,
        patches: list[AbstractSurfacePatch],
        untrimmed_ctrl: list[Array],
        untrimmed_w: list[Array],
        untrimmed_r1_uv: list[Array],
        untrimmed_r2_uv: list[Array],
        s_trim_lo: list[Array],
        s_trim_hi: list[Array],
        /,
    ) -> tuple[list[Array], list[Array], list[Array], list[Array]]:
        trimmed_rib_ctrl_pre_flip: list[Array] = []
        trimmed_r1_uv: list[Array] = []
        trimmed_r2_uv: list[Array] = []
        trimmed_v_knots: list[Array] = []
        for slot in range(len(self.edge_indices)):
            f_rib = self.edge_ribbon_faces[slot]
            ref_rib = self.model.patches[f_rib]
            if not isinstance(ref_rib, BSplineSurfacePatch):
                raise RuntimeError("Ribbon face lost its BSplineSurfacePatch carrier.")
            if (
                self.corner_vertices
                or untrimmed_ctrl[slot].shape[1] != ref_rib.control_points.shape[1]
            ):
                rib_ctrl, rib_w, r1_uv_t, r2_uv_t = _jax_reparam_ribbon_and_rails_v(
                    untrimmed_ctrl[slot],
                    untrimmed_w[slot],
                    untrimmed_r1_uv[slot],
                    untrimmed_r2_uv[slot],
                    self.orig_v_knots[slot],
                    3,
                    s_trim_lo[slot],
                    s_trim_hi[slot],
                    self.target_greville[slot],
                    self.target_lu[slot],
                )
            else:
                rib_ctrl = untrimmed_ctrl[slot]
                rib_w = untrimmed_w[slot]
                r1_uv_t = untrimmed_r1_uv[slot]
                r2_uv_t = untrimmed_r2_uv[slot]
            trimmed_rib_ctrl_pre_flip.append(rib_ctrl)
            trimmed_r1_uv.append(r1_uv_t)
            trimmed_r2_uv.append(r2_uv_t)
            trimmed_v_knots.append(ref_rib.v_knots)
            if self.edge_u_flipped[slot]:
                rib_ctrl = rib_ctrl[::-1]
                rib_w = rib_w[::-1]
            rib_dom = self.ref_patch_domains[f_rib]
            if rib_dom is None:
                raise RuntimeError("Missing static parameter domain for ribbon surface.")
            patches[f_rib] = _RealizedBSplineSurfacePatch(
                rib_ctrl,
                rib_w,
                ref_rib.u_knots,
                ref_rib.v_knots,
                ref_rib.u_degree,
                ref_rib.v_degree,
                parameter_domain=rib_dom,
            )
        return trimmed_rib_ctrl_pre_flip, trimmed_r1_uv, trimmed_r2_uv, trimmed_v_knots

    def _realize_coons_faces(
        self,
        patches: list[AbstractSurfacePatch],
        trimmed_rib_ctrl_pre_flip: list[Array],
        trimmed_r1_uv: list[Array],
        trimmed_r2_uv: list[Array],
        trimmed_v_knots: list[Array],
        /,
    ) -> None:
        coons_neighbors = (
            (3, 0, 1, 0),  # south: start=west(0), end=east(0)
            (0, 1, 2, 1),  # east:  start=south(1), end=north(1)
            (3, 1, 1, 1),  # north: start=west(1), end=east(1)
            (0, 0, 2, 0),  # west:  start=south(0), end=north(0)
        )
        for cf in self.coons_faces:
            src_patch = self.source.patches[cf.src_face]
            ref_patch = self.model.patches[cf.ref_face]
            if not isinstance(ref_patch, BSplineSurfacePatch):
                raise RuntimeError(
                    "Coons support face lost its BSplineSurfacePatch carrier."
                )

            rail_uv_ends: dict[int, tuple[Array, Array]] = {}
            rail_uv_curves: dict[int, tuple[Array, Array]] = {}
            rail_3d_ctrls: dict[int, Array] = {}
            for k in range(4):
                if cf.side_kinds[k] != "rail":
                    continue
                slot = cf.side_slots[k]
                uv_c = (
                    trimmed_r1_uv[slot]
                    if cf.side_rail_sides[k] == 0
                    else trimmed_r2_uv[slot]
                )
                vk_c = trimmed_v_knots[slot]
                r3_c = (
                    trimmed_rib_ctrl_pre_flip[slot][0]
                    if cf.side_rail_sides[k] == 0
                    else trimmed_rib_ctrl_pre_flip[slot][-1]
                )
                if cf.side_reversed[k]:
                    uv_c, vk_c, r3_c = uv_c[::-1], 1.0 - vk_c[::-1], r3_c[::-1]
                rail_uv_curves[k] = (uv_c, vk_c)
                rail_uv_ends[k] = (uv_c[0], uv_c[-1])
                rail_3d_ctrls[k] = r3_c

            def side_eval_array(
                k: int,
                taus: Array,
                cf_loc: _BoundCoonsFaceData = cf,
                r_curves: dict[int, tuple[Array, Array]] = rail_uv_curves,
                r_ends: dict[int, tuple[Array, Array]] = rail_uv_ends,
            ) -> Array:
                if cf_loc.side_kinds[k] == "rail":
                    uv_c, vk_c = r_curves[k]
                    return jax.vmap(
                        lambda tau: _jax_eval_bspline_curve_1d(uv_c, vk_c, 3, tau)
                    )(taus)
                sn, s_end, en, e_end = coons_neighbors[k]
                uv_st = r_ends[sn][s_end] if sn in r_ends else cf_loc.side_ref_uv_start[k]
                uv_en = r_ends[en][e_end] if en in r_ends else cf_loc.side_ref_uv_end[k]
                if cf_loc.side_is_linear[k]:
                    return (1.0 - taus[:, None]) * uv_st[None, :] + taus[:, None] * uv_en[
                        None, :
                    ]
                src_pc = self.source.geometry.pcurves[cf_loc.side_src_coedges[k]]
                t_st = _jax_project_point_to_curve(
                    src_pc,
                    uv_st,
                    jnp.asarray(cf_loc.side_t_start_ref[k], dtype=jnp.float64),
                )
                t_en = _jax_project_point_to_curve(
                    src_pc,
                    uv_en,
                    jnp.asarray(cf_loc.side_t_end_ref[k], dtype=jnp.float64),
                )
                raw = jax.vmap(lambda tau: src_pc.evaluate(t_st + tau * (t_en - t_st)))(
                    taus
                )
                return (
                    raw
                    + (1.0 - taus[:, None]) * (uv_st - raw[0])[None, :]
                    + taus[:, None] * (uv_en - raw[-1])[None, :]
                )

            cs_arr = side_eval_array(0, cf.s_params)
            cn_arr = side_eval_array(2, cf.s_params)
            cw_arr = side_eval_array(3, cf.t_params)
            ce_arr = side_eval_array(1, cf.t_params)
            p00, p10, p01, p11 = cs_arr[0], cs_arr[-1], cn_arr[0], cn_arr[-1]
            s_g = cf.s_params[:, None, None]
            t_g = cf.t_params[None, :, None]
            phi_grid = (
                (1.0 - t_g) * cs_arr[:, None, :]
                + t_g * cn_arr[:, None, :]
                + (1.0 - s_g) * cw_arr[None, :, :]
                + s_g * ce_arr[None, :, :]
                - (1.0 - s_g) * (1.0 - t_g) * p00[None, None, :]
                - s_g * (1.0 - t_g) * p10[None, None, :]
                - (1.0 - s_g) * t_g * p01[None, None, :]
                - s_g * t_g * p11[None, None, :]
            )
            ns_c, nt_c = cf.s_params.shape[0], cf.t_params.shape[0]
            pts_grid = jax.vmap(src_patch.evaluate)(
                phi_grid.reshape((ns_c * nt_c, 2))
            ).reshape((ns_c, nt_c, 3))
            tmp_s = _solve_factored_rhs(cf.mat_s_lu, pts_grid)
            ctrl_c = _solve_factored_rhs(cf.mat_t_lu, tmp_s.transpose(1, 0, 2)).transpose(
                1, 0, 2
            )
            for k in range(4):
                m_ref = cf.side_refine_mat[k]
                if m_ref is not None and k in rail_3d_ctrls:
                    pinned = m_ref @ rail_3d_ctrls[k]
                    if k == 0:
                        ctrl_c = ctrl_c.at[:, 0, :].set(pinned)
                    elif k == 2:
                        ctrl_c = ctrl_c.at[:, -1, :].set(pinned)
                    elif k == 3:
                        ctrl_c = ctrl_c.at[0, :, :].set(pinned)
                    else:
                        ctrl_c = ctrl_c.at[-1, :, :].set(pinned)
            if cf.s_flipped:
                ctrl_c = ctrl_c[::-1, :, :]
            cf_dom = self.ref_patch_domains[cf.ref_face]
            if cf_dom is None:
                raise RuntimeError("Missing static parameter domain for Coons surface.")
            patches[cf.ref_face] = _RealizedBSplineSurfacePatch(
                ctrl_c,
                ref_patch.weights,
                ref_patch.u_knots,
                ref_patch.v_knots,
                ref_patch.u_degree,
                ref_patch.v_degree,
                parameter_domain=cf_dom,
            )

    def _realize_topology_carriers(
        self, patches: list[AbstractSurfacePatch], /
    ) -> tuple[Array, list[BRepCurve], list[BRepCurve], Array, Array]:
        orig_g = self.model.geometry
        vertex_pts = orig_g.vertex_points
        curves = list(orig_g.curves)
        pcurves = list(orig_g.pcurves)
        edge_ranges = orig_g.edge_ranges
        bounds = self.model.parameter_bounds

        face_coedges: dict[int, list[tuple[int, int]]] = {}
        for f_i, loops in enumerate(orig_g.face_loops):
            for loop in loops:
                for ce in loop:
                    face_coedges.setdefault(orig_g.coedge_edges[ce], []).append((f_i, ce))

        updated_verts: dict[int, Array] = {}
        updated_edges: set[int] = set()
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
            t0_f, t1_f = self.edge_ranges_static[e_i]
            uv_start = pc_owner.evaluate(jnp.asarray(t0_f, dtype=jnp.float64))
            uv_end = pc_owner.evaluate(jnp.asarray(t1_f, dtype=jnp.float64))
            v0, v1 = orig_g.edge_vertices[e_i]
            updated_verts[v0] = rpatch.evaluate(uv_start)
            updated_verts[v1] = rpatch.evaluate(uv_end)
            updated_edges.add(e_i)
            src_c = orig_g.curves[c_idx]
            grev_c = self.edge_bspline_grev[e_i]
            lu_c = self.edge_bspline_lu[e_i]
            if (
                isinstance(src_c, BSplineCurve)
                and grev_c is not None
                and lu_c is not None
            ):
                uv_eval = jax.vmap(pc_owner.evaluate)(grev_c)
                hw_eval, w_eval = jax.vmap(
                    lambda uv, rp=rpatch: _jax_eval_bspline_surface_homogeneous(
                        rp.control_points,
                        rp.weights,
                        rp.u_knots,
                        rp.v_knots,
                        rp.u_degree,
                        rp.v_degree,
                        uv,
                    )
                )(uv_eval)
                sol_whw = _solve_factored_rhs(
                    lu_c, jnp.concatenate((w_eval[:, None], hw_eval), axis=1)
                )
                new_w = sol_whw[:, 0]
                new_c_ctrl = sol_whw[:, 1:] / new_w[:, None]
                c_dom = self.ref_curve_domains[c_idx]
                if c_dom is None:
                    raise RuntimeError(
                        "Missing static parameter domain for edge BSplineCurve."
                    )
                curves[c_idx] = _RealizedBSplineCurve(
                    new_c_ctrl,
                    new_w,
                    src_c.knots,
                    src_c.degree,
                    parameter_domain=c_dom,
                )

        if updated_verts:
            idx_arr = jnp.asarray(tuple(updated_verts.keys()), dtype=jnp.int32)
            val_arr = jnp.stack(tuple(updated_verts.values()), axis=0)
            vertex_pts = vertex_pts.at[idx_arr].set(val_arr)

        # Update unblended edges whose endpoints moved.
        for e_i, c_idx in enumerate(orig_g.edge_curves):
            if c_idx < 0 or e_i in updated_edges:
                continue
            v0, v1 = orig_g.edge_vertices[e_i]
            if v0 not in updated_verts and v1 not in updated_verts:
                continue
            t0_f, t1_f = self.edge_ranges_static[e_i]
            p0, p1 = vertex_pts[v0], vertex_pts[v1]
            cur_c = curves[c_idx]
            if isinstance(cur_c, (LineCurve, ExactLineCurve)):
                slope = (p1 - p0) / (t1_f - t0_f)
                orig_p = p0 - t0_f * slope
                curves[c_idx] = _RealizedLineCurve(
                    orig_p, slope, parameter_domain=(t0_f, t1_f)
                )
                updated_edges.add(e_i)
            elif isinstance(cur_c, CircleCurve):
                d0, d1 = p0 - cur_c.center, p1 - cur_c.center
                ang0_raw = jnp.arctan2(
                    jnp.dot(d0, cur_c.second_axis), jnp.dot(d0, cur_c.first_axis)
                )
                ang1_raw = jnp.arctan2(
                    jnp.dot(d1, cur_c.second_axis), jnp.dot(d1, cur_c.first_axis)
                )
                t0_new = t0_f + jnp.arctan2(
                    jnp.sin(ang0_raw - t0_f), jnp.cos(ang0_raw - t0_f)
                )
                t1_new = t1_f + jnp.arctan2(
                    jnp.sin(ang1_raw - t1_f), jnp.cos(ang1_raw - t1_f)
                )
                edge_ranges = edge_ranges.at[e_i].set(jnp.stack((t0_new, t1_new)))
                updated_edges.add(e_i)
            elif isinstance(cur_c, BSplineCurve):
                t0_new = _jax_project_point_to_curve(
                    cur_c, p0, jnp.asarray(t0_f, dtype=jnp.float64)
                )
                t1_new = _jax_project_point_to_curve(
                    cur_c, p1, jnp.asarray(t1_f, dtype=jnp.float64)
                )
                edge_ranges = edge_ranges.at[e_i].set(jnp.stack((t0_new, t1_new)))
                updated_edges.add(e_i)

        # Update p-curves and dynamic parameter_bounds on PlanePatch faces.
        for f_i, patch in enumerate(patches):
            if not isinstance(patch, PlanePatch):
                continue
            plane_patch = patch
            uv_pts_face: list[Array] = []
            for loop in orig_g.face_loops[f_i]:
                for ce in loop:
                    e_i = orig_g.coedge_edges[ce]
                    c_idx = orig_g.edge_curves[e_i]
                    if c_idx < 0:
                        continue
                    cur_c = curves[c_idx]
                    if isinstance(cur_c, _RealizedLineCurve):
                        u0 = _plane_uv_jax(plane_patch, cur_c.origin)
                        u1 = _plane_uv_jax(plane_patch, cur_c.origin + cur_c.direction)
                        pc_new = _RealizedLineCurve(
                            u0, u1 - u0, parameter_domain=cur_c.parameter_domain
                        )
                        pcurves[ce] = pc_new
                        uv_pts_face.append(pc_new.evaluate(edge_ranges[e_i, 0]))
                        uv_pts_face.append(pc_new.evaluate(edge_ranges[e_i, 1]))
                    elif isinstance(cur_c, _RealizedBSplineCurve):
                        uv_ctrl = jax.vmap(
                            lambda pt, pp=plane_patch: _plane_uv_jax(pp, pt)
                        )(cur_c.control_points)
                        pcurves[ce] = _RealizedBSplineCurve(
                            uv_ctrl,
                            cur_c.weights,
                            cur_c.knots,
                            cur_c.degree,
                            parameter_domain=cur_c.parameter_domain,
                        )
                        uv_pts_face.append(uv_ctrl)
                    else:
                        pc_existing = pcurves[ce]
                        ts_s = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
                        t_eval = edge_ranges[e_i, 0] + ts_s * (
                            edge_ranges[e_i, 1] - edge_ranges[e_i, 0]
                        )
                        uv_pts_face.append(jax.vmap(pc_existing.evaluate)(t_eval))
            if uv_pts_face:
                flat_uv = jnp.concatenate(
                    [p.reshape((-1, 2)) for p in uv_pts_face], axis=0
                )
                uv_lo = jnp.min(flat_uv, axis=0) - 1.0e-6
                uv_hi = jnp.max(flat_uv, axis=0) + 1.0e-6
                bounds = bounds.at[f_i, 0].set(uv_lo).at[f_i, 1].set(uv_hi)

        # Update p-curves on non-planar kept support faces.
        for f_i, entries in zip(
            self.non_planar_face_ids, self.non_planar_pcurves, strict=True
        ):
            patch = patches[f_i]
            for entry in entries:
                e_i = entry.edge_index
                if e_i not in updated_edges:
                    continue
                c_idx = orig_g.edge_curves[e_i]
                if c_idx < 0:
                    continue
                cur_c = curves[c_idx]
                orig_pc = orig_g.pcurves[entry.coedge_index]
                if entry.kind == "bspline" and isinstance(orig_pc, BSplineCurve):
                    pts_3d = jax.vmap(cur_c.evaluate)(entry.grev)
                    uv_proj = jax.vmap(
                        lambda pt, seed, p=patch: _jax_project_point_to_patch(p, pt, seed)
                    )(pts_3d, entry.uv_ref)
                    uv_ctrl = _solve_factored_rhs(entry.mat_lu, uv_proj)
                    pc_dom = self.ref_pcurve_domains[entry.coedge_index]
                    if pc_dom is None:
                        raise RuntimeError(
                            "Missing static parameter domain for BSpline p-curve."
                        )
                    pcurves[entry.coedge_index] = _RealizedBSplineCurve(
                        uv_ctrl,
                        orig_pc.weights,
                        orig_pc.knots,
                        orig_pc.degree,
                        parameter_domain=pc_dom,
                    )
                elif entry.kind == "line":
                    t0_f, t1_f = self.edge_ranges_static[e_i]
                    p0_e = cur_c.evaluate(jnp.asarray(t0_f, dtype=jnp.float64))
                    p1_e = cur_c.evaluate(jnp.asarray(t1_f, dtype=jnp.float64))
                    u0_e = _jax_project_point_to_patch(patch, p0_e, entry.uv_ref[0])
                    u1_e = _jax_project_point_to_patch(patch, p1_e, entry.uv_ref[1])
                    slope_u = (u1_e - u0_e) / (t1_f - t0_f)
                    pcurves[entry.coedge_index] = _RealizedLineCurve(
                        u0_e - t0_f * slope_u,
                        slope_u,
                        parameter_domain=(t0_f, t1_f),
                    )

        # Pre-wrap untouched B-spline carriers using static precomputed domains so
        # BRepParameterGeometry.__init__ never concretizes traced knots under jax.jit.
        for f_i, p_item in enumerate(patches):
            if isinstance(p_item, BSplineSurfacePatch):
                p_dom = self.ref_patch_domains[f_i]
                if p_dom is not None:
                    patches[f_i] = _RealizedBSplineSurfacePatch(
                        p_item.control_points,
                        p_item.weights,
                        p_item.u_knots,
                        p_item.v_knots,
                        p_item.u_degree,
                        p_item.v_degree,
                        parameter_domain=p_dom,
                    )
        for c_i, c_item in enumerate(curves):
            if isinstance(c_item, BSplineCurve):
                c_dom = self.ref_curve_domains[c_i]
                if c_dom is not None:
                    curves[c_i] = _RealizedBSplineCurve(
                        c_item.control_points,
                        c_item.weights,
                        c_item.knots,
                        c_item.degree,
                        parameter_domain=c_dom,
                        period=c_item.period,
                        period_symbol=c_item.native_period_symbol(),
                    )
        for ce_i, pc_item in enumerate(pcurves):
            if isinstance(pc_item, BSplineCurve):
                pc_dom = self.ref_pcurve_domains[ce_i]
                if pc_dom is not None:
                    pcurves[ce_i] = _RealizedBSplineCurve(
                        pc_item.control_points,
                        pc_item.weights,
                        pc_item.knots,
                        pc_item.degree,
                        parameter_domain=pc_dom,
                        period=pc_item.period,
                        period_symbol=pc_item.native_period_symbol(),
                    )
        return vertex_pts, curves, pcurves, edge_ranges, bounds

    def _realize_dynamic_parts(
        self, state: DesignState, /
    ) -> tuple[
        tuple[AbstractSurfacePatch, ...],
        Array,
        tuple[AbstractCurve, ...],
        tuple[AbstractCurve, ...],
        Array,
        Array,
    ]:
        is_chamfer = self.profile in ("chamfer_two_distance", "chamfer_distance_angle")
        d1_val, d2_val = self._read_chamfer_distances(state, is_chamfer)
        (
            untrimmed_ctrl,
            untrimmed_w,
            untrimmed_r1_uv,
            untrimmed_r2_uv,
            laws_read,
        ) = self._realize_untrimmed_ribbons(state, is_chamfer, d1_val, d2_val)
        patches = list(self.model.patches)
        s_trim_lo, s_trim_hi = self._realize_corner_caps(
            state,
            patches,
            untrimmed_ctrl,
            untrimmed_w,
            untrimmed_r1_uv,
            untrimmed_r2_uv,
            laws_read,
            d1_val,
            d2_val,
        )
        (
            trimmed_rib_ctrl_pre_flip,
            trimmed_r1_uv,
            trimmed_r2_uv,
            trimmed_v_knots,
        ) = self._realize_trimmed_ribbons(
            patches,
            untrimmed_ctrl,
            untrimmed_w,
            untrimmed_r1_uv,
            untrimmed_r2_uv,
            s_trim_lo,
            s_trim_hi,
        )
        self._realize_coons_faces(
            patches,
            trimmed_rib_ctrl_pre_flip,
            trimmed_r1_uv,
            trimmed_r2_uv,
            trimmed_v_knots,
        )
        vertex_pts, curves, pcurves, edge_ranges, bounds = (
            self._realize_topology_carriers(patches)
        )
        return (
            tuple(patches),
            vertex_pts,
            tuple(curves),
            tuple(pcurves),
            edge_ranges,
            bounds,
        )

    def realize(self, state: DesignState, /) -> BRepParameterGeometry:
        patches, vertex_pts, curves, pcurves, edge_ranges, bounds = (
            _compiled_realize_rolling_ball_parts(self, state)
        )
        return BRepParameterGeometry(
            patches=patches,
            source_geometry=self.model.geometry,
            parameter_bounds=bounds,
            orientation=self.model.orientation,
            trim_domains=self.model.trim_domains,
            triangle_parameters=None,
            source_patches=self.model.patches,
            vertex_points=vertex_pts,
            curves=curves,
            pcurves=pcurves,
            edge_ranges=edge_ranges,
        )


@eqx.filter_jit
def _compiled_realize_rolling_ball_parts(
    bound_map: _BoundRollingBallBlendParameterMap,
    state: DesignState,
) -> tuple[
    tuple[AbstractSurfacePatch, ...],
    Array,
    tuple[AbstractCurve, ...],
    tuple[AbstractCurve, ...],
    Array,
    Array,
]:
    return bound_map._realize_dynamic_parts(state)


__all__ = [
    "PlanarFilletRadiusMap",
    "RollingBallBlendParameterMap",
]
