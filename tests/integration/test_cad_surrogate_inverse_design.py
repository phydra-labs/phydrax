#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""End-to-end integration tests for CAD-operator bridges, NURBS constraints, and inverse design."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

from phydrax import PortMapping, units
from phydrax._physical import SpatialCoordinateContract
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.applications.compressible_flow import (
    AerodynamicCADSurfaceFunctional,
    CompressibleAerodynamicReference,
)
from phydrax.discretization.iga import BSplineGrid, NURBSGeometryState
from phydrax.discretization.iga._basis import TensorSplineBasisSpec
from phydrax.discretization.iga._volume import BlockComplex, TensorNURBSVolume
from phydrax.geometry import (
    AnchoredCorrectionKind as GeometryAnchoredCorrectionKind,
    CompiledGeometry,
    Sphere,
)
from phydrax.geometry.brep import (
    AbstractBoundBRepParameterMap,
    AbstractBRepParameterMap,
    assemble_brep_model,
    brep_box,
    BRepModel,
    BRepParameterGeometry,
    BRepTessellationPolicy,
    BSplineCurve,
    BSplineSurfacePatch,
    FixedTopologyBRepSource,
    NURBSQuadraturePlan,
    prepare_nurbs_patch_split,
    prepare_nurbs_quadrature,
    untrim_brep_model,
    UntrimmedAtlasParameterMap,
    UntrimmedBRepAtlas,
)
from phydrax.geometry.brep._constructors import _Builder
from phydrax.geometry.brep._differentiable import (
    _FixedTopologyBRepKernel,
    _RealizedBSplineSurfacePatch,
)
from phydrax.geometry.brep._patches import ExactLineCurve
from phydrax.geometry.design import (
    AnchoredCorrectionKind,
    CADSurrogateDesignEvaluator,
    CADSurrogateEvaluation,
    certify_cad_design,
    DesignConstraintSystem,
    DesignParameterization,
    DesignState,
    ExteriorClearance,
    InteriorClearance,
    ParameterBinding,
    ParameterId,
    SurfaceCurvatureUpperBound,
    SurfaceRegularityLowerBound,
    SurfaceVolumeLowerBound,
)
from phydrax.geometry.design._schema import _ParameterCollector
from phydrax.geometry.operator import (
    nurbs_patch_samples_from_brep,
    nurbs_patch_samples_from_patches,
    nurbs_patch_samples_from_realization,
    nurbs_patch_samples_from_split,
    nurbs_patch_samples_from_untrimmed_atlas,
)
from phydrax.nn.operator import (
    CANTO,
    nurbs_patch_samples_from_brep as operator_nurbs_from_brep,
    nurbs_patch_samples_from_patches as operator_nurbs_from_patches,
    nurbs_patch_samples_from_realization as operator_nurbs_from_realization,
    nurbs_patch_samples_from_split as operator_nurbs_from_split,
    nurbs_patch_samples_from_untrimmed_atlas as operator_nurbs_from_untrimmed_atlas,
    OperatorFieldSpec,
    OperatorQuerySpec,
    OperatorTask,
    OperatorTrainingEvidence,
)
from phydrax.nn.operator.training import OperatorDTypePolicy, TrainedOperator
from phydrax.optim import (
    AnchoredTargetMethod,
    AnchoredTargetProblem,
    Bounds,
    minimize,
    OptimizationTermination,
    SciPyMinimize,
    solve_anchored_target,
    SQP,
)


_SI = SpatialCoordinateContract.si()
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_KNOTS_DEG1 = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
_KNOTS_DEG2 = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
_EXACT_KNOTS_DEG1 = (Fraction(0), Fraction(0), Fraction(1), Fraction(1))
_EXACT_KNOTS_DEG2 = (
    Fraction(0),
    Fraction(0),
    Fraction(0),
    Fraction(1),
    Fraction(1),
    Fraction(1),
)
_AHMED_NOMINAL = (1.044, 0.288, 0.389, 0.100, 0.222, 0.095)
_AHMED_BOUNDS = (
    (0.90, 1.25),  # length
    (0.24, 0.36),  # height
    (0.32, 0.48),  # width
    (0.06, 0.16),  # front_arc_radius
    (0.12, 0.32),  # slant_length
    (0.04, 0.16),  # slant_height
)


def _frac(value: float, /) -> Fraction:
    return Fraction.from_float(float(value))


def _build_ahmed_13patch_brep(
    length: float = _AHMED_NOMINAL[0],
    height: float = _AHMED_NOMINAL[1],
    width: float = _AHMED_NOMINAL[2],
    front_arc_radius: float = _AHMED_NOMINAL[3],
    slant_length: float = _AHMED_NOMINAL[4],
    slant_height: float = _AHMED_NOMINAL[5],
) -> BRepModel:
    """Build an exact watertight 13-patch NURBS Ahmed body (4 rational nose + 9 planar)."""
    f_l = _frac(length)
    f_h = _frac(height)
    f_w = _frac(width)
    f_r = _frac(front_arc_radius)
    f_ls = _frac(slant_length)
    f_hs = _frac(slant_height)
    f_hw = f_w / 2
    f_hz = f_h / 2
    f_xs = f_l - f_ls
    f_zb = f_h - f_hs
    f_s2 = _frac(_INV_SQRT2)
    z = Fraction(0)
    o = Fraction(1)
    h = Fraction(1, 2)

    def make_front_patch(sy: int, sz: int) -> BSplineSurfacePatch:
        z0 = f_hz
        z1 = f_h if sz > 0 else z
        zm = (z0 + z1) / 2
        y0 = z
        y1 = f_hw if sy > 0 else -f_hw
        ym = (y0 + y1) / 2
        ecp = (
            ((z, y0, z0), (z, y0, z1), (f_r, y0, z1)),
            ((z, y1, z0), (z, y1, z1), (f_r, ym, z1)),
            ((f_r, y1, z0), (f_r, y1, zm), (f_r, y1, z1)),
        )
        ew = (
            (o, f_s2, o),
            (f_s2, h, o),
            (o, o, o),
        )
        if sy * sz > 0:
            ecp = tuple(tuple(ecp[j][i] for j in range(3)) for i in range(3))
            ew = tuple(tuple(ew[j][i] for j in range(3)) for i in range(3))
        cp = np.asarray(
            [[[float(c) for c in pt] for pt in row] for row in ecp], dtype=np.float64
        )
        w = np.asarray([[float(val) for val in row] for row in ew], dtype=np.float64)
        return BSplineSurfacePatch(
            cp,
            w,
            _KNOTS_DEG2,
            _KNOTS_DEG2,
            2,
            2,
            exact_control_points=ecp,
            exact_weights=ew,
            exact_u_knots=_EXACT_KNOTS_DEG2,
            exact_v_knots=_EXACT_KNOTS_DEG2,
        )

    def make_quad_patch(
        p00: tuple[Fraction, Fraction, Fraction],
        p10: tuple[Fraction, Fraction, Fraction],
        p11: tuple[Fraction, Fraction, Fraction],
        p01: tuple[Fraction, Fraction, Fraction],
    ) -> BSplineSurfacePatch:
        ecp = ((p00, p01), (p10, p11))
        ew = ((o, o), (o, o))
        cp = np.asarray(
            [[[float(c) for c in pt] for pt in row] for row in ecp], dtype=np.float64
        )
        return BSplineSurfacePatch(
            cp,
            np.ones((2, 2), dtype=np.float64),
            _KNOTS_DEG1,
            _KNOTS_DEG1,
            1,
            1,
            exact_control_points=ecp,
            exact_weights=ew,
            exact_u_knots=_EXACT_KNOTS_DEG1,
            exact_v_knots=_EXACT_KNOTS_DEG1,
        )

    p_fbl = make_front_patch(-1, -1)
    p_fbr = make_front_patch(+1, -1)
    p_ftr = make_front_patch(+1, +1)
    p_ftl = make_front_patch(-1, +1)
    p_roof = make_quad_patch(
        (f_r, -f_hw, f_h), (f_xs, -f_hw, f_h), (f_xs, f_hw, f_h), (f_r, f_hw, f_h)
    )
    p_slant = make_quad_patch(
        (f_xs, -f_hw, f_h), (f_l, -f_hw, f_zb), (f_l, f_hw, f_zb), (f_xs, f_hw, f_h)
    )
    p_rear = make_quad_patch(
        (f_l, -f_hw, z), (f_l, f_hw, z), (f_l, f_hw, f_zb), (f_l, -f_hw, f_zb)
    )
    p_fmain = make_quad_patch(
        (f_r, f_hw, z), (f_xs, f_hw, z), (f_xs, -f_hw, z), (f_r, -f_hw, z)
    )
    p_frear = make_quad_patch(
        (f_xs, f_hw, z), (f_l, f_hw, z), (f_l, -f_hw, z), (f_xs, -f_hw, z)
    )
    p_lmain = make_quad_patch(
        (f_r, -f_hw, z), (f_xs, -f_hw, z), (f_xs, -f_hw, f_h), (f_r, -f_hw, f_h)
    )
    p_lrear = make_quad_patch(
        (f_xs, -f_hw, z), (f_l, -f_hw, z), (f_l, -f_hw, f_zb), (f_xs, -f_hw, f_h)
    )
    p_rmain = make_quad_patch(
        (f_r, f_hw, f_h), (f_xs, f_hw, f_h), (f_xs, f_hw, z), (f_r, f_hw, z)
    )
    p_rrear = make_quad_patch(
        (f_xs, f_hw, f_h), (f_l, f_hw, f_zb), (f_l, f_hw, z), (f_xs, f_hw, z)
    )

    builder = _Builder()
    v_exact: dict[int, tuple[Fraction, Fraction, Fraction]] = {}

    def add_vertex(ept: tuple[Fraction, Fraction, Fraction]) -> int:
        vid = builder.vertex([float(c) for c in ept], exact_point=ept)
        v_exact[vid] = ept
        return vid

    v_nose = add_vertex((z, z, f_hz))
    v_r_bm = add_vertex((f_r, z, z))
    v_r_tm = add_vertex((f_r, z, f_h))
    v_r_lm = add_vertex((f_r, -f_hw, f_hz))
    v_r_rm = add_vertex((f_r, f_hw, f_hz))
    v_r_bl = add_vertex((f_r, -f_hw, z))
    v_r_br = add_vertex((f_r, f_hw, z))
    v_r_tl = add_vertex((f_r, -f_hw, f_h))
    v_r_tr = add_vertex((f_r, f_hw, f_h))
    v_s_bl = add_vertex((f_xs, -f_hw, z))
    v_s_br = add_vertex((f_xs, f_hw, z))
    v_s_tl = add_vertex((f_xs, -f_hw, f_h))
    v_s_tr = add_vertex((f_xs, f_hw, f_h))
    v_l_bl = add_vertex((f_l, -f_hw, z))
    v_l_br = add_vertex((f_l, f_hw, z))
    v_l_tl = add_vertex((f_l, -f_hw, f_zb))
    v_l_tr = add_vertex((f_l, f_hw, f_zb))

    def add_arc_edge(emid: tuple[Fraction, Fraction, Fraction], v_end: int) -> int:
        ecp = (v_exact[v_nose], emid, v_exact[v_end])
        ew = (o, f_s2, o)
        curve = BSplineCurve(
            np.asarray([[float(c) for c in pt] for pt in ecp], dtype=np.float64),
            np.asarray([1.0, _INV_SQRT2, 1.0], dtype=np.float64),
            _KNOTS_DEG2,
            2,
            exact_control_points=ecp,
            exact_weights=ew,
            exact_knots=_EXACT_KNOTS_DEG2,
        )
        return builder.edge(curve, 0.0, 1.0, v_nose, v_end)

    def add_line_edge(va: int, vb: int) -> int:
        return builder.edge(ExactLineCurve(v_exact[va], v_exact[vb]), 0.0, 1.0, va, vb)

    e_n_bm = add_arc_edge((z, z, z), v_r_bm)
    e_n_tm = add_arc_edge((z, z, f_h), v_r_tm)
    e_n_lm = add_arc_edge((z, -f_hw, f_hz), v_r_lm)
    e_n_rm = add_arc_edge((z, f_hw, f_hz), v_r_rm)

    e_r_bm_bl = add_line_edge(v_r_bm, v_r_bl)
    e_r_bm_br = add_line_edge(v_r_bm, v_r_br)
    e_r_tm_tl = add_line_edge(v_r_tm, v_r_tl)
    e_r_tm_tr = add_line_edge(v_r_tm, v_r_tr)
    e_r_lm_bl = add_line_edge(v_r_lm, v_r_bl)
    e_r_lm_tl = add_line_edge(v_r_lm, v_r_tl)
    e_r_rm_br = add_line_edge(v_r_rm, v_r_br)
    e_r_rm_tr = add_line_edge(v_r_rm, v_r_tr)

    e_rs_bl = add_line_edge(v_r_bl, v_s_bl)
    e_rs_br = add_line_edge(v_r_br, v_s_br)
    e_rs_tl = add_line_edge(v_r_tl, v_s_tl)
    e_rs_tr = add_line_edge(v_r_tr, v_s_tr)

    e_s_top = add_line_edge(v_s_tl, v_s_tr)
    e_s_bot = add_line_edge(v_s_bl, v_s_br)
    e_s_l = add_line_edge(v_s_bl, v_s_tl)
    e_s_r = add_line_edge(v_s_br, v_s_tr)

    e_sl_bl = add_line_edge(v_s_bl, v_l_bl)
    e_sl_br = add_line_edge(v_s_br, v_l_br)
    e_sl_tl = add_line_edge(v_s_tl, v_l_tl)
    e_sl_tr = add_line_edge(v_s_tr, v_l_tr)

    e_l_top = add_line_edge(v_l_tl, v_l_tr)
    e_l_bot = add_line_edge(v_l_bl, v_l_br)
    e_l_l = add_line_edge(v_l_bl, v_l_tl)
    e_l_r = add_line_edge(v_l_br, v_l_tr)

    unit = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)

    def add_face(
        patch: BSplineSurfacePatch,
        tag: str,
        segs: list[tuple[int, int, tuple[Fraction, Fraction], tuple[Fraction, Fraction]]],
    ) -> None:
        coedges: list[int] = []
        for eid, sense, u0, u1 in segs:
            p0, p1 = (u0, u1) if sense == 1 else (u1, u0)
            coedges.append(builder.coedge(eid, sense, ExactLineCurve(p0, p1)))
        builder.face(patch, unit, 1, tag, [coedges])

    add_face(
        p_fbl,
        "front_bl",
        [
            (e_n_bm, +1, (z, z), (o, z)),
            (e_r_bm_bl, +1, (o, z), (o, o)),
            (e_r_lm_bl, -1, (o, o), (z, o)),
            (e_n_lm, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_fbr,
        "front_br",
        [
            (e_n_rm, +1, (z, z), (o, z)),
            (e_r_rm_br, +1, (o, z), (o, o)),
            (e_r_bm_br, -1, (o, o), (z, o)),
            (e_n_bm, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_ftr,
        "front_tr",
        [
            (e_n_tm, +1, (z, z), (o, z)),
            (e_r_tm_tr, +1, (o, z), (o, o)),
            (e_r_rm_tr, -1, (o, o), (z, o)),
            (e_n_rm, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_ftl,
        "front_tl",
        [
            (e_n_lm, +1, (z, z), (o, z)),
            (e_r_lm_tl, +1, (o, z), (o, o)),
            (e_r_tm_tl, -1, (o, o), (z, o)),
            (e_n_tm, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_roof,
        "roof",
        [
            (e_rs_tl, +1, (z, z), (o, z)),
            (e_s_top, +1, (o, z), (o, o)),
            (e_rs_tr, -1, (o, o), (z, o)),
            (e_r_tm_tr, -1, (z, o), (z, h)),
            (e_r_tm_tl, +1, (z, h), (z, z)),
        ],
    )
    add_face(
        p_slant,
        "slant",
        [
            (e_sl_tl, +1, (z, z), (o, z)),
            (e_l_top, +1, (o, z), (o, o)),
            (e_sl_tr, -1, (o, o), (z, o)),
            (e_s_top, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_rear,
        "rear_base",
        [
            (e_l_bot, +1, (z, z), (o, z)),
            (e_l_r, +1, (o, z), (o, o)),
            (e_l_top, -1, (o, o), (z, o)),
            (e_l_l, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_fmain,
        "floor_main",
        [
            (e_rs_br, +1, (z, z), (o, z)),
            (e_s_bot, -1, (o, z), (o, o)),
            (e_rs_bl, -1, (o, o), (z, o)),
            (e_r_bm_bl, -1, (z, o), (z, h)),
            (e_r_bm_br, +1, (z, h), (z, z)),
        ],
    )
    add_face(
        p_frear,
        "floor_rear",
        [
            (e_sl_br, +1, (z, z), (o, z)),
            (e_l_bot, -1, (o, z), (o, o)),
            (e_sl_bl, -1, (o, o), (z, o)),
            (e_s_bot, +1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_lmain,
        "left_main",
        [
            (e_rs_bl, +1, (z, z), (o, z)),
            (e_s_l, +1, (o, z), (o, o)),
            (e_rs_tl, -1, (o, o), (z, o)),
            (e_r_lm_tl, -1, (z, o), (z, h)),
            (e_r_lm_bl, +1, (z, h), (z, z)),
        ],
    )
    add_face(
        p_lrear,
        "left_rear",
        [
            (e_sl_bl, +1, (z, z), (o, z)),
            (e_l_l, +1, (o, z), (o, o)),
            (e_sl_tl, -1, (o, o), (z, o)),
            (e_s_l, -1, (z, o), (z, z)),
        ],
    )
    add_face(
        p_rmain,
        "right_main",
        [
            (e_rs_tr, +1, (z, z), (o, z)),
            (e_s_r, -1, (o, z), (o, o)),
            (e_rs_br, -1, (o, o), (z, o)),
            (e_r_rm_br, -1, (z, o), (z, h)),
            (e_r_rm_tr, +1, (z, h), (z, z)),
        ],
    )
    add_face(
        p_rrear,
        "right_rear",
        [
            (e_sl_tr, +1, (z, z), (o, z)),
            (e_l_r, -1, (o, z), (o, o)),
            (e_sl_br, -1, (o, o), (z, o)),
            (e_s_r, +1, (z, o), (z, z)),
        ],
    )

    geometry, patches, bounds, orientation, tags, _ = builder.geometry(solid=True)
    return assemble_brep_model(
        geometry,
        patches,
        bounds,
        orientation,
        tags,
        coordinate_contract=_SI,
        source_id="ahmed-13patch",
        trim_domains=(None,) * len(patches),
    )


def _realize_ahmed_patches_jax(
    length: Array,
    height: Array,
    width: Array,
    front_arc_radius: Array,
    slant_length: Array,
    slant_height: Array,
) -> tuple[_RealizedBSplineSurfacePatch, ...]:
    """Pure-JAX differentiable realization of the 13 NURBS patches for the Ahmed body."""
    hw = 0.5 * width
    hz = 0.5 * height
    xs = length - slant_length
    zb = height - slant_height
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    k1 = jnp.asarray(_KNOTS_DEG1, dtype=jnp.float64)
    k2 = jnp.asarray(_KNOTS_DEG2, dtype=jnp.float64)
    w_quad = jnp.ones((2, 2), dtype=jnp.float64)
    w_front = jnp.asarray(
        [[1.0, _INV_SQRT2, 1.0], [_INV_SQRT2, 0.5, 1.0], [1.0, 1.0, 1.0]],
        dtype=jnp.float64,
    )
    unit_domain = ((0.0, 0.0), (1.0, 1.0))

    def front(sy: float, sz: float) -> _RealizedBSplineSurfacePatch:
        z0 = hz
        z1 = height if sz > 0.0 else zero
        zm = 0.5 * (z0 + z1)
        y0 = zero
        y1 = hw if sy > 0.0 else -hw
        ym = 0.5 * (y0 + y1)
        cp = jnp.stack(
            (
                jnp.stack(
                    (
                        jnp.stack((zero, y0, z0)),
                        jnp.stack((zero, y0, z1)),
                        jnp.stack((front_arc_radius, y0, z1)),
                    )
                ),
                jnp.stack(
                    (
                        jnp.stack((zero, y1, z0)),
                        jnp.stack((zero, y1, z1)),
                        jnp.stack((front_arc_radius, ym, z1)),
                    )
                ),
                jnp.stack(
                    (
                        jnp.stack((front_arc_radius, y1, z0)),
                        jnp.stack((front_arc_radius, y1, zm)),
                        jnp.stack((front_arc_radius, y1, z1)),
                    )
                ),
            ),
            axis=0,
        )
        w = w_front
        if sy * sz > 0.0:
            cp = jnp.transpose(cp, (1, 0, 2))
            w = jnp.transpose(w, (1, 0))
        return _RealizedBSplineSurfacePatch(
            cp, w, k2, k2, 2, 2, parameter_domain=unit_domain
        )

    def quad(
        p00: tuple[Array, Array, Array],
        p10: tuple[Array, Array, Array],
        p11: tuple[Array, Array, Array],
        p01: tuple[Array, Array, Array],
    ) -> _RealizedBSplineSurfacePatch:
        cp = jnp.stack(
            (
                jnp.stack((jnp.stack(p00), jnp.stack(p01))),
                jnp.stack((jnp.stack(p10), jnp.stack(p11))),
            ),
            axis=0,
        )
        return _RealizedBSplineSurfacePatch(
            cp, w_quad, k1, k1, 1, 1, parameter_domain=unit_domain
        )

    return (
        front(-1.0, -1.0),
        front(+1.0, -1.0),
        front(+1.0, +1.0),
        front(-1.0, +1.0),
        quad(
            (front_arc_radius, -hw, height),
            (xs, -hw, height),
            (xs, hw, height),
            (front_arc_radius, hw, height),
        ),
        quad((xs, -hw, height), (length, -hw, zb), (length, hw, zb), (xs, hw, height)),
        quad(
            (length, -hw, zero), (length, hw, zero), (length, hw, zb), (length, -hw, zb)
        ),
        quad(
            (front_arc_radius, hw, zero),
            (xs, hw, zero),
            (xs, -hw, zero),
            (front_arc_radius, -hw, zero),
        ),
        quad((xs, hw, zero), (length, hw, zero), (length, -hw, zero), (xs, -hw, zero)),
        quad(
            (front_arc_radius, -hw, zero),
            (xs, -hw, zero),
            (xs, -hw, height),
            (front_arc_radius, -hw, height),
        ),
        quad((xs, -hw, zero), (length, -hw, zero), (length, -hw, zb), (xs, -hw, height)),
        quad(
            (front_arc_radius, hw, height),
            (xs, hw, height),
            (xs, hw, zero),
            (front_arc_radius, hw, zero),
        ),
        quad((xs, hw, height), (length, hw, zb), (length, hw, zero), (xs, hw, zero)),
    )


@final
class _BoundAhmedParameterMap(AbstractBoundBRepParameterMap):
    model: BRepModel
    length_binding: ParameterBinding = eqx.field(static=True)
    height_binding: ParameterBinding = eqx.field(static=True)
    width_binding: ParameterBinding = eqx.field(static=True)
    radius_binding: ParameterBinding = eqx.field(static=True)
    slant_length_binding: ParameterBinding = eqx.field(static=True)
    slant_height_binding: ParameterBinding = eqx.field(static=True)

    def realize(self, state: DesignState, /) -> BRepParameterGeometry:
        patches = _realize_ahmed_patches_jax(
            self.length_binding.read(state),
            self.height_binding.read(state),
            self.width_binding.read(state),
            self.radius_binding.read(state),
            self.slant_length_binding.read(state),
            self.slant_height_binding.read(state),
        )
        return BRepParameterGeometry(
            patches=patches,
            source_geometry=self.model.geometry,
            parameter_bounds=self.model.parameter_bounds,
            orientation=self.model.orientation,
            trim_domains=self.model.trim_domains,
            source_patches=self.model.patches,
        )


@final
class _AhmedParameterMap(AbstractBRepParameterMap):
    nominal: tuple[float, float, float, float, float, float] = eqx.field(static=True)

    def compile(
        self, context: _ParameterCollector, model: BRepModel, /
    ) -> AbstractBoundBRepParameterMap:
        names = (
            "length",
            "height",
            "width",
            "front_arc_radius",
            "slant_length",
            "slant_height",
        )
        scales = (1.0, 0.3, 0.4, 0.1, 0.2, 0.1)
        bindings = tuple(
            context.bind(
                ParameterId("ahmed", name),
                jnp.asarray(val, dtype=jnp.float64),
                role="length",
                physical_scale=scale,
                bounds=bound,
                trainable=True,
            )
            for name, val, scale, bound in zip(
                names, self.nominal, scales, _AHMED_BOUNDS, strict=True
            )
        )
        return _BoundAhmedParameterMap(
            model=model,
            length_binding=bindings[0],
            height_binding=bindings[1],
            width_binding=bindings[2],
            radius_binding=bindings[3],
            slant_length_binding=bindings[4],
            slant_height_binding=bindings[5],
        )


def _state_value(state: DesignState, parameter_id: ParameterId, /) -> Array:
    return state.values[state.schema.index(parameter_id)]


def _make_aero_ref(
    reference_area: float, reference_length: float = 1.0
) -> CompressibleAerodynamicReference:
    return CompressibleAerodynamicReference(
        0.0,
        2.0,
        1.0,
        reference_area,
        reference_length,
        np.zeros((3,), dtype=np.float64),
        np.eye(3, dtype=np.float64),
    )


def _ahmed_params_from_state(
    state: DesignState, /
) -> tuple[float, float, float, float, float, float]:
    names = (
        "length",
        "height",
        "width",
        "front_arc_radius",
        "slant_length",
        "slant_height",
    )
    values = tuple(
        float(_state_value(state, ParameterId("ahmed", name))) for name in names
    )
    return (
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
    )


def _make_compact_canto(seed: int = 0) -> CANTO:
    return CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels=4,
        geometry_source_key="geometry",
        surface_query_key="surface",
        width=12,
        geometry_depth=1,
        physics_depth=1,
        decoder_depth=1,
        num_heads=2,
        control_latents=2,
        knot_latents=1,
        pool_depth=1,
        pool_self_depth=0,
        geometry_pool_depth=1,
        geometry_pool_self_depth=0,
        num_geometry_latents=4,
        use_rotary=True,
        dtype=jnp.float64,
        key=jr.key(seed),
    )


def _central_fd_grad(
    fn: Callable[[Array], Array], x: Array, eps: float = 1.0e-6
) -> np.ndarray:
    x_np = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_np)
    for idx in range(x_np.size):
        step = np.zeros_like(x_np)
        step[idx] = eps
        f_plus = float(fn(jnp.asarray(x_np + step, dtype=jnp.float64)))
        f_minus = float(fn(jnp.asarray(x_np - step, dtype=jnp.float64)))
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad


@final
class _DragLiftResponseExtractor(StrictModule, NonTrainableState):
    functional: AerodynamicCADSurfaceFunctional

    def __call__(self, evaluation: CADSurrogateEvaluation, /) -> Array:
        loads = self.functional.loads(evaluation.quadrature_state, evaluation.prediction)
        return jnp.stack(
            (
                loads.force_coefficients[self.functional.drag_axis],
                loads.force_coefficients[self.functional.lift_axis],
            )
        )


def _max_atlas_seam_gap(atlas: UntrimmedBRepAtlas, /) -> float:
    """Evaluate max Euclidean gap along every shared topological adjacency edge."""
    samples = np.linspace(0.0, 1.0, 9, dtype=np.float64)

    def side_uv(side: int, ts: np.ndarray) -> np.ndarray:
        zeros = np.zeros_like(ts)
        ones = np.ones_like(ts)
        if side == 0:
            return np.stack((ts, zeros), axis=-1)
        if side == 1:
            return np.stack((ones, ts), axis=-1)
        if side == 2:
            return np.stack((ts, ones), axis=-1)
        return np.stack((zeros, ts), axis=-1)

    max_gap = 0.0
    for adj in atlas.adjacencies:
        t_left = samples
        t_right = samples if adj.orientation_sign > 0 else (1.0 - samples)
        pts_left = np.asarray(
            atlas.patches[adj.left_patch].evaluate(
                jnp.asarray(side_uv(adj.left_side, t_left), dtype=jnp.float64)
            ),
            dtype=np.float64,
        )
        pts_right = np.asarray(
            atlas.patches[adj.right_patch].evaluate(
                jnp.asarray(side_uv(adj.right_side, t_right), dtype=jnp.float64)
            ),
            dtype=np.float64,
        )
        gap = float(np.max(np.linalg.norm(pts_left - pts_right, axis=-1)))
        max_gap = max(max_gap, gap)
    return max_gap


def _reconstruct_deformed_atlas(
    atlas: UntrimmedBRepAtlas, pool: ArrayLike, /
) -> UntrimmedBRepAtlas:
    pool_arr = np.asarray(pool, dtype=np.float64)
    realized = atlas.realize_patches(pool_arr)
    patches = tuple(
        BSplineSurfacePatch(
            np.asarray(patch.control_points, dtype=np.float64),
            np.asarray(patch.weights, dtype=np.float64),
            np.asarray(patch.u_knots, dtype=np.float64),
            np.asarray(patch.v_knots, dtype=np.float64),
            patch.u_degree,
            patch.v_degree,
        )
        for patch in realized
    )
    return UntrimmedBRepAtlas(
        homogeneous_pool=pool_arr,
        patches=patches,
        patch_pool_indices=atlas.patch_pool_indices,
        parent_face_indices=atlas.parent_face_indices,
        parent_entity_ids=atlas.parent_entity_ids,
        physical_tags=atlas.physical_tags,
        adjacencies=atlas.adjacencies,
        evidence=atlas.evidence,
        coordinate_contract=atlas.coordinate_contract,
        is_solid=atlas.is_solid,
        source_model_id=atlas.source_model_id,
        atlas_id=f"{atlas.atlas_id}:deformed",
    )


# ---------------------------------------------------------------------------
# 1. All 5 NURBS sample factories (1D, 2D, 3D + differentiable paths)


def test_nurbs_patch_samples_factories_1d_2d_3d_and_differentiable_paths() -> None:
    # Verify operator facade deferred re-exports resolve identically.
    assert operator_nurbs_from_patches is nurbs_patch_samples_from_patches
    assert operator_nurbs_from_untrimmed_atlas is nurbs_patch_samples_from_untrimmed_atlas
    assert operator_nurbs_from_brep is nurbs_patch_samples_from_brep
    assert operator_nurbs_from_realization is nurbs_patch_samples_from_realization
    assert operator_nurbs_from_split is nurbs_patch_samples_from_split

    # 1D rational quarter-circle arc of radius 2 in xy-plane (arc length = pi).
    radius = 2.0
    arc = BSplineCurve(
        np.asarray(
            [[radius, 0.0, 0.0], [radius, radius, 0.0], [0.0, radius, 0.0]],
            dtype=np.float64,
        ),
        np.asarray([1.0, _INV_SQRT2, 1.0], dtype=np.float64),
        np.asarray([2.0, 2.0, 2.0, 5.0, 5.0, 5.0], dtype=np.float64),
        2,
    )
    s1d = nurbs_patch_samples_from_patches(
        (arc,),
        quadrature_points_per_span=6,
        max_patches=2,
        max_ctrl=4,
        max_knots=8,
        dtype=jnp.float64,
    )
    assert s1d.param_dim == 1
    assert s1d.control_points.shape == (2, 4, 3)
    assert s1d.control_weights.shape == (2, 4)
    assert s1d.knot_vectors[0].shape == (2, 8)
    assert s1d.patch_measure is not None
    assert s1d.patch_centroids is not None
    assert np.isclose(float(s1d.patch_measure[0]), math.pi, rtol=1.0e-5)
    assert float(s1d.patch_measure[1]) == 0.0
    expected_arc_centroid = np.asarray(
        [4.0 / math.pi, 4.0 / math.pi, 0.0], dtype=np.float64
    )
    assert np.allclose(
        np.asarray(s1d.patch_centroids[0]), expected_arc_centroid, atol=1.0e-4
    )
    # Normalized knot vector starts at 0 and ends at 1 on active knot slots.
    active_knots = np.asarray(s1d.knot_vectors[0][0, :6], dtype=np.float64)
    assert np.allclose(active_knots, _KNOTS_DEG2, atol=1.0e-12)

    # 3D TensorNURBSVolume & BlockComplex (2x3x4 cuboid + 1x3x4 adjacent block).
    grid = BSplineGrid(_KNOTS_DEG1, 1)
    basis3d = TensorSplineBasisSpec((grid, grid, grid))

    def make_cuboid_volume(
        block_id: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
    ) -> TensorNURBSVolume:
        xs = np.asarray([x0, x1], dtype=np.float64)
        ys = np.asarray([y0, y1], dtype=np.float64)
        zs = np.asarray([z0, z1], dtype=np.float64)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        cp = np.stack((xx, yy, zz), axis=-1)
        w = np.ones((2, 2, 2), dtype=np.float64)
        return TensorNURBSVolume(block_id, basis3d, NURBSGeometryState(cp, w))

    vol_a = make_cuboid_volume("block_a", 0.0, 2.0, 0.0, 3.0, 0.0, 4.0)
    vol_b = make_cuboid_volume("block_b", 2.0, 3.0, 0.0, 3.0, 0.0, 4.0)
    s3d_single = nurbs_patch_samples_from_patches((vol_a,), dtype=jnp.float64)
    assert s3d_single.param_dim == 3
    assert s3d_single.patch_measure is not None
    assert s3d_single.patch_centroids is not None
    assert np.isclose(float(s3d_single.patch_measure[0]), 24.0, rtol=1.0e-12)
    assert np.allclose(
        np.asarray(s3d_single.patch_centroids[0]),
        np.asarray([1.0, 1.5, 2.0]),
        atol=1.0e-12,
    )
    block_complex = BlockComplex((vol_a, vol_b))
    s3d_complex = nurbs_patch_samples_from_patches(block_complex, dtype=jnp.float64)
    assert s3d_complex.param_dim == 3
    assert s3d_complex.control_points.shape == (2, 8, 3)
    assert s3d_complex.patch_measure is not None
    assert np.allclose(
        np.asarray(s3d_complex.patch_measure), np.asarray([24.0, 12.0]), rtol=1.0e-12
    )

    # 2D B-Rep, UntrimmedBRepAtlas, FixedTopologyBRepRealization, and PreparedNURBSPatchSplit.
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    s_brep = nurbs_patch_samples_from_brep(box, dtype=jnp.float64)
    assert s_brep.param_dim == 2
    assert s_brep.control_points.shape[0] == 6
    assert s_brep.patch_measure is not None
    assert np.isclose(float(jnp.sum(s_brep.patch_measure)), 22.0, rtol=1.0e-10)

    atlas = untrim_brep_model(box)
    qplan = prepare_nurbs_quadrature(atlas, order=2)
    s_atlas = nurbs_patch_samples_from_untrimmed_atlas(
        atlas, quadrature_plan=qplan, dtype=jnp.float64
    )
    assert s_atlas.patch_measure is not None
    assert np.isclose(float(jnp.sum(s_atlas.patch_measure)), 22.0, rtol=1.0e-10)

    # Pure-JAX differentiability of nurbs_patch_samples_from_untrimmed_atlas w.r.t. pool.
    @jax.jit
    def atlas_area_loss(pool: Array) -> Array:
        samples = nurbs_patch_samples_from_untrimmed_atlas(
            atlas, homogeneous_pool=pool, quadrature_plan=qplan, dtype=jnp.float64
        )
        measure = samples.patch_measure
        centroids = samples.patch_centroids
        if measure is None or centroids is None:
            raise RuntimeError("Expected populated patch_measure and patch_centroids.")
        return jnp.sum(measure) + 0.1 * jnp.sum(centroids**2)

    pool0 = atlas.homogeneous_pool
    grad_pool = np.asarray(jax.grad(atlas_area_loss)(pool0), dtype=np.float64)
    assert np.all(np.isfinite(grad_pool))
    # Spot-check finite differences on vertex 0 x-coordinate.
    delta = np.zeros_like(np.asarray(pool0, dtype=np.float64))
    delta[0, 0] = 1.0e-6
    fd_00 = (
        float(atlas_area_loss(jnp.asarray(np.asarray(pool0) + delta)))
        - float(atlas_area_loss(jnp.asarray(np.asarray(pool0) - delta)))
    ) / (2.0e-6)
    assert np.isclose(grad_pool[0, 0], fd_00, rtol=1.0e-5, atol=1.0e-6)

    # PreparedNURBSPatchSplit from atlas and from realization.
    split_plan = prepare_nurbs_patch_split(
        atlas, strategy="uniform", splits_u=2, splits_v=2
    )
    s_split = nurbs_patch_samples_from_split(
        split_plan, atlas, homogeneous_pool=pool0, dtype=jnp.float64
    )
    assert s_split.control_points.shape[0] == 24
    assert s_split.patch_measure is not None
    assert np.isclose(float(jnp.sum(s_split.patch_measure)), 22.0, rtol=1.0e-10)

    @jax.jit
    def split_area_loss(pool: Array) -> Array:
        samples = nurbs_patch_samples_from_split(
            split_plan, atlas, homogeneous_pool=pool, dtype=jnp.float64
        )
        measure = samples.patch_measure
        if measure is None:
            raise RuntimeError("Expected populated patch_measure.")
        return jnp.sum(measure)

    grad_split = np.asarray(jax.grad(split_area_loss)(pool0), dtype=np.float64)
    assert np.all(np.isfinite(grad_split))
    assert float(np.linalg.norm(grad_split)) > 0.0

    # Realization path (differentiable w.r.t. DesignState coordinates).
    box_model = atlas.to_brep_model()
    source = FixedTopologyBRepSource(
        box_model,
        parameter_map=UntrimmedAtlasParameterMap(atlas, active_faces=(0,)),
        quadrature_plan=qplan,
    )
    compiled = source.compile()
    param = DesignParameterization(compiled.state)
    kernel = compiled.kernel
    assert isinstance(kernel, _FixedTopologyBRepKernel)

    @jax.jit
    def realized_loss(z: Array) -> Array:
        state = param.expand(z)
        realization = kernel.realize(state)
        samples = nurbs_patch_samples_from_realization(
            realization, quadrature_plan=qplan, dtype=jnp.float64
        )
        split_samples = nurbs_patch_samples_from_split(
            split_plan, realization, dtype=jnp.float64
        )
        if samples.patch_measure is None or split_samples.patch_measure is None:
            raise RuntimeError("Expected populated patch_measure.")
        return jnp.sum(samples.patch_measure) + 0.25 * jnp.sum(
            split_samples.patch_measure
        )

    z0 = param.initial_coordinates
    grad_z = np.asarray(jax.grad(realized_loss)(z0), dtype=np.float64)
    assert np.all(np.isfinite(grad_z))
    assert np.allclose(
        grad_z, _central_fd_grad(realized_loss, z0), rtol=1.0e-5, atol=1.0e-6
    )


# ---------------------------------------------------------------------------
# 2. Exact 13-patch Ahmed body + 4 reverse-mode AD pathways + frozen surrogate


def test_ahmed_13patch_nurbs_body_ad_pathways_and_frozen_surrogate() -> None:
    model = _build_ahmed_13patch_brep()
    assert len(model.patches) == 13
    nurbs_patches = tuple(
        patch for patch in model.patches if isinstance(patch, BSplineSurfacePatch)
    )
    assert len(nurbs_patches) == 13

    cert = certify_cad_design(model)
    assert cert.regularity_certified is True
    assert cert.min_certified_jacobian > 0.0
    assert cert.embedding_certified is True
    assert cert.self_intersection_confirmed is False
    # Rational degree-2 nose faces currently report unsupported interval mass extension.
    assert cert.mass_properties.status == ("unsupported",)
    assert cert.accepted is False
    assert any("mass properties (unsupported)" in reason for reason in cert.reasons)

    qplan = prepare_nurbs_quadrature(nurbs_patches, order=2)
    split_plan = prepare_nurbs_patch_split(
        nurbs_patches, strategy="uniform", splits_u=2, splits_v=1
    )
    source = FixedTopologyBRepSource(
        model,
        parameter_map=_AhmedParameterMap(_AHMED_NOMINAL),
        quadrature_plan=qplan,
    )
    compiled = source.compile()
    parameterization = DesignParameterization(compiled.state)
    assert parameterization.dimension == 6

    canto = _make_compact_canto(seed=7)
    aero_ref = _make_aero_ref(reference_area=0.112, reference_length=1.044)
    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=0.5,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    vol_c = SurfaceVolumeLowerBound(0.10, qplan, scale=0.1)
    reg_c = SurfaceRegularityLowerBound(1.0e-3, qplan, scale=1.0e-2)
    curv_p = SurfaceCurvatureUpperBound(50.0, qplan, kind="principal", scale=50.0)
    curv_m = SurfaceCurvatureUpperBound(50.0, qplan, kind="mean", scale=50.0)
    curv_g = SurfaceCurvatureUpperBound(2500.0, qplan, kind="gaussian", scale=2500.0)

    evaluator = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        parameterization,
        qplan,
        functional,
        surface_split=split_plan,
        geometric_constraints=(vol_c, reg_c, curv_p, curv_m, curv_g),
        geometry_input_name="geometry",
        surface_anchor_input_name="geometry",
        surface_query_name="surface",
    )

    z0 = parameterization.initial_coordinates
    ev0 = evaluator.evaluate(z0)
    assert bool(ev0.valid) is True
    assert ev0.equalities.shape == (0,)
    # 1 lift + 1 volume + N_q regularity + 3*N_q curvature constraints
    n_q = qplan.active_mask.shape[0]
    assert ev0.inequalities.shape == (1 + 1 + 4 * n_q,)

    # Verify all 4 reverse-mode AD pathways against central finite differences (< 1e-5).
    @jax.jit
    def drag_fn(z: Array) -> Array:
        ev = evaluator.evaluate(z)
        return functional.loads(ev.quadrature_state, ev.prediction).force_coefficients[0]

    @jax.jit
    def lift_fn(z: Array) -> Array:
        ev = evaluator.evaluate(z)
        return functional.loads(ev.quadrature_state, ev.prediction).force_coefficients[2]

    @jax.jit
    def volume_fn(z: Array) -> Array:
        return evaluator.evaluate(z).quadrature_state.enclosed_volume

    @jax.jit
    def j_min_fn(z: Array) -> Array:
        return evaluator.evaluate(z).quadrature_state.minimum_jacobian

    # Check public signed_margin matches the evaluator's reused curvature inequality slice.
    curv_p_slice = slice(2 + n_q, 2 + 2 * n_q)
    np.testing.assert_allclose(
        np.asarray(ev0.inequalities[curv_p_slice], dtype=np.float64),
        np.asarray(
            curv_p.signed_margin(compiled.kernel, compiled.schema, ev0.state),
            dtype=np.float64,
        ),
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    @jax.jit
    def curvature_sum_fn(z: Array) -> Array:
        ev = evaluator.evaluate(z)
        return jnp.sum(ev.inequalities[curv_p_slice])

    for name, fn in (
        ("drag", drag_fn),
        ("lift", lift_fn),
        ("volume", volume_fn),
        ("j_min", j_min_fn),
        ("principal_curvature", curvature_sum_fn),
    ):
        ad_grad = np.asarray(jax.grad(fn)(z0), dtype=np.float64)
        fd_grad = _central_fd_grad(fn, z0, eps=1.0e-6)
        assert np.all(np.isfinite(ad_grad)), f"Non-finite AD gradient for {name}"
        assert np.allclose(ad_grad, fd_grad, rtol=1.0e-5, atol=1.0e-5), (
            f"AD vs FD mismatch for {name}: ad={ad_grad}, fd={fd_grad}"
        )

    # Verify surrogate parameters receive strictly zero gradients (frozen surrogate).
    def loss_wrt_model(model_arg: CANTO) -> Array:
        ev_mod = eqx.tree_at(lambda e: e.frozen_surrogate.model, evaluator, model_arg)
        return ev_mod.evaluate(z0).objective

    model_grads = eqx.filter_grad(loss_wrt_model)(canto)
    grad_leaves = [
        np.asarray(leaf, dtype=np.float64)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(model_grads, eqx.is_array))
    ]
    assert grad_leaves
    assert all(float(np.max(np.abs(leaf))) == 0.0 for leaf in grad_leaves)

    # Verify TrainedOperator execution path matches raw CANTO evaluation & gradients.
    task = OperatorTask(
        "ahmed-surface-aero",
        revision="1",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "geometry",
                channels=0,
                role="source",
                source_name="geometry",
                representation="geometry",
            ),
            OperatorFieldSpec(
                "surface",
                channels=4,
                role="target",
                query_name="surface",
                dimension=units.DIMENSIONLESS,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "surface",
                geometry_kind="point_cloud",
                coordinate_components=("x", "y", "z"),
                coordinate_dimensions=(units.LENGTH, units.LENGTH, units.LENGTH),
            ),
        ),
    )
    port = task.field_by_name["surface"].value_port()
    trained = TrainedOperator(
        canto,
        task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"surface": port},
        port_mapping=PortMapping(outputs=((port.port_id, port.port_id),)),
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64", compute_dtype="float64"
        ),
    )
    trained_evaluator = CADSurrogateDesignEvaluator(
        trained,
        compiled,
        parameterization,
        qplan,
        functional,
        surface_split=split_plan,
        geometric_constraints=(vol_c, reg_c),
        geometry_input_name="geometry",
        surface_anchor_input_name="geometry",
        surface_query_name="surface",
    )
    ev_trained = trained_evaluator.evaluate(z0)
    assert np.isclose(
        float(ev_trained.objective), float(ev0.objective), rtol=1.0e-12, atol=1.0e-12
    )
    grad_trained = np.asarray(
        jax.grad(lambda z: trained_evaluator.evaluate(z).objective)(z0), dtype=np.float64
    )
    grad_raw = np.asarray(jax.grad(drag_fn)(z0), dtype=np.float64)
    assert np.allclose(grad_trained, grad_raw, rtol=1.0e-10, atol=1.0e-10)


# ---------------------------------------------------------------------------
# 3. Constrained shape optimization with BOTH native SQP and SciPyMinimize("SLSQP")


def test_ahmed_constrained_shape_optimization_sqp_and_slsqp() -> None:
    model = _build_ahmed_13patch_brep()
    nurbs_patches = tuple(
        patch for patch in model.patches if isinstance(patch, BSplineSurfacePatch)
    )
    qplan = prepare_nurbs_quadrature(nurbs_patches, order=2)
    source = FixedTopologyBRepSource(
        model,
        parameter_map=_AhmedParameterMap(_AHMED_NOMINAL),
        quadrature_plan=qplan,
    )
    compiled = source.compile()
    parameterization = DesignParameterization(compiled.state)
    canto = _make_compact_canto(seed=19)
    aero_ref = _make_aero_ref(reference_area=0.112, reference_length=1.044)

    # Probe nominal state to set active, physically meaningful constraint thresholds.
    probe_func = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=None,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    probe_eval = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        parameterization,
        qplan,
        probe_func,
        geometry_input_name="geometry",
        surface_query_name="surface",
    ).evaluate(parameterization.initial_coordinates)
    probe_loads = probe_func.loads(probe_eval.quadrature_state, probe_eval.prediction)

    v0 = float(probe_eval.quadrature_state.enclosed_volume)
    lift_cap = float(probe_loads.force_coefficients[2]) + 0.05
    j_floor = 0.5 * float(probe_eval.quadrature_state.minimum_jacobian)

    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=lift_cap,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    evaluator = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        parameterization,
        qplan,
        functional,
        geometric_constraints=(
            SurfaceVolumeLowerBound(v0, qplan, scale=v0),
            SurfaceRegularityLowerBound(j_floor, qplan, scale=j_floor),
        ),
        geometry_input_name="geometry",
        surface_query_name="surface",
    )
    problem = evaluator.minimization_problem(problem_id="ahmed-drag-min")
    z0 = parameterization.initial_coordinates
    d0 = float(probe_loads.force_coefficients[0])

    solvers: list[tuple[str, Any, OptimizationTermination]] = [
        (
            "native_sqp",
            SQP(merit_penalty=50.0, qp_maximum_steps=100),
            OptimizationTermination(
                absolute_optimality=1.0e-5,
                maximum_steps=20,
            ),
        ),
        (
            "scipy_slsqp",
            SciPyMinimize("SLSQP", options={"maxiter": 20, "ftol": 1.0e-7}),
            OptimizationTermination(absolute_optimality=1.0e-4, maximum_steps=20),
        ),
    ]

    lower = np.asarray(parameterization.lower_bounds, dtype=np.float64)
    upper = np.asarray(parameterization.upper_bounds, dtype=np.float64)

    for solver_name, method, termination in solvers:
        result = minimize(problem, z0, method=method, termination=termination)
        z_star = np.asarray(result.parameters, dtype=np.float64)
        assert np.all(np.isfinite(z_star)), (
            f"{solver_name} returned non-finite parameters"
        )
        assert np.all(z_star >= lower - 1.0e-6) and np.all(z_star <= upper + 1.0e-6)

        ev_star = evaluator.evaluate(z_star)
        loads_star = functional.loads(ev_star.quadrature_state, ev_star.prediction)
        d_star = float(loads_star.force_coefficients[0])
        l_star = float(loads_star.force_coefficients[2])
        v_star = float(ev_star.quadrature_state.enclosed_volume)
        j_star = float(ev_star.quadrature_state.minimum_jacobian)

        assert d_star < d0, (
            f"{solver_name} did not strictly reduce drag ({d_star} >= {d0})"
        )
        assert v_star >= v0 - 1.0e-4, (
            f"{solver_name} violated volume bound ({v_star} < {v0})"
        )
        assert l_star <= lift_cap + 1.0e-4, (
            f"{solver_name} violated lift cap ({l_star} > {lift_cap})"
        )
        assert j_star >= j_floor - 1.0e-4, (
            f"{solver_name} violated Jacobian bound ({j_star} < {j_floor})"
        )

        # Reconstruct optimized BRepModel and verify regularity & embedding certification.
        opt_model = _build_ahmed_13patch_brep(*_ahmed_params_from_state(ev_star.state))
        opt_cert = certify_cad_design(opt_model)
        assert opt_cert.regularity_certified is True
        assert opt_cert.min_certified_jacobian > 0.0
        assert opt_cert.embedding_certified is True
        assert opt_cert.self_intersection_confirmed is False


# ---------------------------------------------------------------------------
# 4. Multifidelity trust-region optimization via AnchoredTargetProblem (host)


def test_ahmed_multifidelity_trust_region_anchored_target() -> None:
    model = _build_ahmed_13patch_brep()
    nurbs_patches = tuple(
        patch for patch in model.patches if isinstance(patch, BSplineSurfacePatch)
    )
    qplan = prepare_nurbs_quadrature(nurbs_patches, order=2)
    source = FixedTopologyBRepSource(
        model,
        parameter_map=_AhmedParameterMap(_AHMED_NOMINAL),
        quadrature_plan=qplan,
    )
    compiled = source.compile()
    parameterization = DesignParameterization(compiled.state)
    canto = _make_compact_canto(seed=31)
    aero_ref = _make_aero_ref(reference_area=0.112, reference_length=1.044)
    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=None,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    evaluator = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        parameterization,
        qplan,
        functional,
        geometry_input_name="geometry",
        surface_query_name="surface",
    )
    extractor = _DragLiftResponseExtractor(functional=functional)
    response_model = evaluator.anchored_response_model(
        response_extractor=extractor,
        correction="additive",
    )

    # Mock host high-fidelity CFD with systematic additive + linear bias relative to CANTO.
    bias_0 = np.asarray([0.15, -0.08], dtype=np.float64)
    bias_slope = np.asarray(
        [
            [0.04, -0.02, 0.03, -0.01, 0.02, -0.02],
            [-0.01, 0.03, -0.02, 0.02, -0.03, 0.01],
        ],
        dtype=np.float64,
    )
    hf_calls = {"count": 0}

    def host_high_fidelity_eval(
        design: Array, args: Any, /
    ) -> tuple[Array, Array, dict[str, Array]]:
        del args
        hf_calls["count"] += 1
        z_host = np.asarray(design, dtype=np.float64)
        ev = evaluator.evaluate(z_host)
        base = np.asarray(extractor(ev), dtype=np.float64)
        hf_val = base + bias_0 + bias_slope @ z_host
        return (
            jnp.asarray(hf_val, dtype=jnp.float64),
            jnp.asarray(True, dtype=jnp.bool_),
            {"call_index": jnp.asarray(float(hf_calls["count"]), dtype=jnp.float64)},
        )

    # Choose a reachable target produced by a perturbed interior design.
    z_target = np.asarray([0.04, -0.03, 0.03, 0.05, -0.04, 0.03], dtype=np.float64)
    target_vals, _, _ = host_high_fidelity_eval(jnp.asarray(z_target), None)
    hf_calls["count"] = 0

    z0 = parameterization.initial_coordinates
    y0, _, _ = host_high_fidelity_eval(z0, None)
    hf_calls["count"] = 0
    scales = jnp.asarray([0.1, 0.1], dtype=jnp.float64)
    initial_error = float(jnp.max(jnp.abs((y0 - target_vals) / scales)))
    assert initial_error > 1.0e-3

    problem = AnchoredTargetProblem(
        host_high_fidelity_eval,
        response_model,
        targets=target_vals,
        response_names=("drag_coefficient", "lift_coefficient"),
        scales=scales,
        bounds=Bounds(parameterization.lower_bounds, parameterization.upper_bounds),
        problem_id="ahmed-anchored-cfd",
    )
    method = AnchoredTargetMethod(
        target_tolerance=1.0e-3,
        initial_radius=0.2,
        maximum_radius=1.0,
        maximum_steps=12,
        maximum_evaluations=12,
        inner_termination=OptimizationTermination(
            absolute_optimality=1.0e-7, maximum_steps=20
        ),
    )
    result = solve_anchored_target(problem, z0, method=method, execution="host")
    assert bool(result.accepted) is True
    assert int(result.accepted_steps) >= 1
    assert hf_calls["count"] >= 2
    assert float(result.target_error) < 0.1 * initial_error
    assert float(result.target_error) <= 1.0e-2


# ---------------------------------------------------------------------------
# 5. Shared-pool free-form NURBS deformation: 0.0 seam gap & full certification


def test_shared_pool_freeform_nurbs_deformation_watertight_and_certified() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    assert atlas.evidence.accepted is True
    qplan = prepare_nurbs_quadrature(atlas, order=2)

    # First verify 0.0 exact seam gap under simultaneous coordinate + rational weight deformation.
    perturbed_pool = np.asarray(atlas.homogeneous_pool, dtype=np.float64).copy()
    perturbed_pool[0, :3] = (
        perturbed_pool[0, :3] / perturbed_pool[0, 3] + np.asarray([-0.12, 0.07, -0.05])
    ) * 1.15
    perturbed_pool[0, 3] = 1.15
    deformed_rat_atlas = _reconstruct_deformed_atlas(atlas, perturbed_pool)
    assert _max_atlas_seam_gap(deformed_rat_atlas) == 0.0

    # Now bind active_faces=(0, 1) via UntrimmedAtlasParameterMap and optimize homogeneous coordinates.
    box_model = atlas.to_brep_model()
    param_map = UntrimmedAtlasParameterMap(
        atlas, active_faces=(0, 1), feature_id="box_pool"
    )
    source = FixedTopologyBRepSource(
        box_model, parameter_map=param_map, quadrature_plan=qplan
    )
    compiled = source.compile()
    coord_param_id = ParameterId("box_pool", "homogeneous_coordinates")
    parameterization = DesignParameterization(compiled.state, (coord_param_id,))

    # Bound reduced coordinate displacements so deformed box remains strictly convex & regular.
    bounded_param = eqx.tree_at(
        lambda p: (p.lower_bounds, p.upper_bounds),
        parameterization,
        (
            jnp.full_like(parameterization.lower_bounds, -0.08),
            jnp.full_like(parameterization.upper_bounds, 0.08),
        ),
    )

    canto = _make_compact_canto(seed=42)
    aero_ref = _make_aero_ref(reference_area=2.0, reference_length=1.0)
    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=None,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    v0 = 6.0
    j_floor = 0.25
    evaluator = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        bounded_param,
        qplan,
        functional,
        geometric_constraints=(
            SurfaceVolumeLowerBound(v0, qplan, scale=v0),
            SurfaceRegularityLowerBound(j_floor, qplan, scale=j_floor),
        ),
        geometry_input_name="geometry",
        surface_query_name="surface",
    )
    z0 = bounded_param.initial_coordinates
    ev0 = evaluator.evaluate(z0)
    problem = evaluator.minimization_problem(problem_id="box-freeform-design")
    result = minimize(
        problem,
        z0,
        method=SciPyMinimize("SLSQP", options={"maxiter": 15, "ftol": 1.0e-7}),
        termination=OptimizationTermination(absolute_optimality=1.0e-4, maximum_steps=15),
    )
    z_star = np.asarray(result.parameters, dtype=np.float64)
    ev_star = evaluator.evaluate(z_star)
    assert float(ev_star.objective) < float(ev0.objective)
    assert float(ev_star.quadrature_state.enclosed_volume) >= v0 - 1.0e-4
    assert float(ev_star.quadrature_state.minimum_jacobian) >= j_floor - 1.0e-4

    # Reconstruct updated homogeneous pool from optimized DesignState.
    active_set = {0, 1}
    active_pool_ids = sorted(
        {
            int(v)
            for p_idx, parent_face in enumerate(atlas.parent_face_indices)
            if parent_face in active_set
            for v in np.asarray(atlas.patch_pool_indices[p_idx], dtype=np.int32).flat
        }
    )
    opt_pool = np.asarray(atlas.homogeneous_pool, dtype=np.float64).copy()
    opt_coords = np.asarray(_state_value(ev_star.state, coord_param_id), dtype=np.float64)
    opt_pool[active_pool_ids, :3] = opt_coords
    assert float(np.max(np.abs(opt_pool - np.asarray(atlas.homogeneous_pool)))) > 1.0e-5

    deformed_atlas = _reconstruct_deformed_atlas(atlas, opt_pool)

    # Exact shared boundary control-point identity and machine-precision seam continuity!
    def _side_pool_edge(indices: np.ndarray, side: int) -> np.ndarray:
        if side == 0:
            return indices[:, 0]
        if side == 1:
            return indices[-1, :]
        if side == 2:
            return indices[:, -1]
        return indices[0, :]

    for adj in deformed_atlas.adjacencies:
        left_idx = np.asarray(
            deformed_atlas.patch_pool_indices[adj.left_patch], dtype=np.int32
        )
        right_idx = np.asarray(
            deformed_atlas.patch_pool_indices[adj.right_patch], dtype=np.int32
        )
        left_edge = _side_pool_edge(left_idx, adj.left_side)
        right_edge = _side_pool_edge(right_idx, adj.right_side)
        if adj.orientation_sign < 0:
            right_edge = right_edge[::-1]
        assert np.array_equal(left_edge, right_edge)
    assert _max_atlas_seam_gap(deformed_atlas) <= 1.0e-14

    # Full post-optimization CAD certification (mass properties + regularity + embedding).
    deformed_model = deformed_atlas.to_brep_model()
    cert = certify_cad_design(deformed_model)
    assert cert.accepted is True, f"Certification failed: {cert.reasons}"
    assert cert.reasons == ()
    assert cert.mass_properties.status == ("certified",)
    vol_lo, vol_hi = (float(v) for v in cert.mass_properties.volume_enclosures[0])
    assert vol_lo >= v0 - 1.0e-4
    assert np.isclose(
        0.5 * (vol_lo + vol_hi),
        float(ev_star.quadrature_state.enclosed_volume),
        rtol=1.0e-5,
    )
    assert cert.regularity_certified is True
    assert cert.min_certified_jacobian > 0.0
    assert cert.embedding_certified is True
    assert cert.self_intersection_confirmed is False
    assert cert.qualification.valid is True


# ---------------------------------------------------------------------------
# 6. Regression, contract, and strict_jax tests for CAD bridge & certification


def test_certify_cad_design_catches_bulging_adjacent_face_self_intersection() -> None:
    """Bulging adjacent faces of a unit box must fail embedding with confirmed crossing."""
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    clean_model = untrim_brep_model(box).to_brep_model()
    clean_cert = certify_cad_design(clean_model)
    assert clean_cert.accepted is True
    assert clean_cert.embedding_certified is True
    assert clean_cert.self_intersection_confirmed is False

    elev_mat = np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)

    def _bulge_face(patch: BSplineSurfacePatch, shift: np.ndarray) -> BSplineSurfacePatch:
        cp1 = np.asarray(patch.control_points, dtype=np.float64)
        cp2 = np.einsum("iu,jv,uvk->ijk", elev_mat, elev_mat, cp1)
        cp2[1, 1] += shift
        return BSplineSurfacePatch(
            cp2, np.ones((3, 3), dtype=np.float64), _KNOTS_DEG2, _KNOTS_DEG2, 2, 2
        )

    bulged_patches = []
    for patch in clean_model.patches:
        assert isinstance(patch, BSplineSurfacePatch)
        cp = np.asarray(patch.control_points, dtype=np.float64)
        if np.allclose(cp[..., 0], 1.0):
            bulged_patches.append(
                _bulge_face(patch, np.asarray([-2.4, 0.0, 0.0], dtype=np.float64))
            )
        elif np.allclose(cp[..., 1], 1.0):
            bulged_patches.append(
                _bulge_face(patch, np.asarray([0.0, -2.4, 0.0], dtype=np.float64))
            )
        else:
            bulged_patches.append(patch)

    bulging_model = assemble_brep_model(
        clean_model.geometry,
        tuple(bulged_patches),
        clean_model.parameter_bounds,
        clean_model.orientation,
        clean_model.physical_tags,
        coordinate_contract=_SI,
        source_id="bulging-unit-box",
        trim_domains=clean_model.trim_domains,
    )
    bulge_cert = certify_cad_design(bulging_model)
    assert bulge_cert.accepted is False
    assert bulge_cert.embedding_certified is False
    assert bulge_cert.self_intersection_confirmed is True
    assert any("adjacent patches" in reason for reason in bulge_cert.reasons)


def test_certify_cad_design_ahmed_worst_aspect_corners_and_refusals() -> None:
    assert AnchoredCorrectionKind is GeometryAnchoredCorrectionKind

    # Worst-aspect corners of the Ahmed parameter bounds still certify embedding.
    worst_corners = (
        (
            _AHMED_BOUNDS[0][0],
            _AHMED_BOUNDS[1][1],
            _AHMED_BOUNDS[2][0],
            _AHMED_BOUNDS[3][1],
            _AHMED_BOUNDS[4][1],
            _AHMED_BOUNDS[5][1],
        ),
        (
            _AHMED_BOUNDS[0][1],
            _AHMED_BOUNDS[1][0],
            _AHMED_BOUNDS[2][1],
            _AHMED_BOUNDS[3][0],
            _AHMED_BOUNDS[4][0],
            _AHMED_BOUNDS[5][0],
        ),
    )
    for params in worst_corners:
        corner_cert = certify_cad_design(
            _build_ahmed_13patch_brep(*params), embedding_max_depth=7
        )
        assert corner_cert.regularity_certified is True
        assert corner_cert.embedding_certified is True
        assert corner_cert.self_intersection_confirmed is False

    # Non-NURBS analytic brep_box must be refused for NURBS certification.
    analytic_box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    analytic_cert = certify_cad_design(analytic_box)
    assert analytic_cert.accepted is False
    assert analytic_cert.regularity_certified is False
    assert analytic_cert.embedding_certified is False
    assert any("non-NURBS faces" in reason for reason in analytic_cert.reasons)

    # check_embedding=False accepts certified mass + regularity while recording embedding:skipped.
    nurbs_box = untrim_brep_model(analytic_box).to_brep_model()
    skip_cert = certify_cad_design(nurbs_box, check_embedding=False)
    assert skip_cert.accepted is True
    assert skip_cert.embedding_certified is False
    assert "embedding:skipped" in skip_cert.qualification.diagnostic_ids

    # Input validation refusals.
    with pytest.raises(TypeError, match="volume_relative_tolerance"):
        certify_cad_design(nurbs_box, volume_relative_tolerance=True)
    with pytest.raises(ValueError, match="volume_relative_tolerance"):
        certify_cad_design(nurbs_box, volume_relative_tolerance=0.0)
    with pytest.raises(ValueError, match="volume_relative_tolerance"):
        certify_cad_design(nurbs_box, volume_relative_tolerance=-1.0e-3)
    with pytest.raises(TypeError, match="check_embedding"):
        certify_cad_design(nurbs_box, check_embedding=1)
    with pytest.raises(TypeError, match="embedding_max_depth"):
        certify_cad_design(nurbs_box, embedding_max_depth=True)
    with pytest.raises(ValueError, match="embedding_max_depth"):
        certify_cad_design(nurbs_box, embedding_max_depth=0)
    with pytest.raises(TypeError, match="analysis_plan_id"):
        certify_cad_design(nurbs_box, analysis_plan_id=123)
    with pytest.raises(ValueError, match="analysis_plan_id"):
        certify_cad_design(nurbs_box, analysis_plan_id=" ")


def test_multispan_bspline_eager_vs_jit_parity_and_max_knots_refusals() -> None:
    # Multi-span non-uniform 1D curve with repeated interior knot and shifted domain [10, 20].
    knots_1d = np.asarray(
        [10.0, 10.0, 10.0, 13.0, 16.0, 16.0, 20.0, 20.0, 20.0], dtype=np.float64
    )
    cp_1d = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.8, 0.1],
            [1.2, 0.4, 0.2],
            [1.8, -0.3, 0.4],
            [2.4, 0.6, 0.1],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    w_1d = np.asarray([1.0, 1.2, 0.9, 1.1, 0.85, 1.0], dtype=np.float64)
    curve_host = BSplineCurve(cp_1d, w_1d, knots_1d, 2)
    eager_1d = nurbs_patch_samples_from_patches(
        (curve_host,), quadrature_points_per_span=4, dtype=jnp.float64
    )

    # Traced multi-span surface patch through jit.
    knots_u = np.asarray([10.0, 10.0, 10.0, 14.0, 20.0, 20.0, 20.0], dtype=np.float64)
    knots_v = np.asarray([2.0, 2.0, 5.0, 5.0, 8.0, 8.0], dtype=np.float64)
    u_grid = np.linspace(0.0, 2.0, 4, dtype=np.float64)
    v_grid = np.linspace(0.0, 1.5, 4, dtype=np.float64)
    uu, vv = np.meshgrid(u_grid, v_grid, indexing="ij")
    cp_2d = np.stack((uu, vv, 0.25 * np.sin(uu) * (vv + 0.5)), axis=-1)
    w_2d = np.ones((4, 4), dtype=np.float64)
    surf_host = BSplineSurfacePatch(cp_2d, w_2d, knots_u, knots_v, 2, 1)
    eager_2d = nurbs_patch_samples_from_patches(
        (surf_host,), quadrature_points_per_span=4, dtype=jnp.float64
    )

    @jax.jit
    def jit_pack_1d(cp_arr: Array, w_arr: Array, kv_arr: Array) -> tuple[Array, Array]:
        from phydrax.geometry.brep._differentiable import _RealizedBSplineCurve

        rc = _RealizedBSplineCurve(cp_arr, w_arr, kv_arr, 2)
        s = nurbs_patch_samples_from_patches(
            (rc,), quadrature_points_per_span=4, dtype=jnp.float64
        )
        assert s.patch_measure is not None and s.patch_centroids is not None
        return s.patch_measure, s.patch_centroids

    @jax.jit
    def jit_pack_2d(
        cp_arr: Array, w_arr: Array, ku_arr: Array, kv_arr: Array
    ) -> tuple[Array, Array]:
        rs = _RealizedBSplineSurfacePatch(
            cp_arr,
            w_arr,
            ku_arr,
            kv_arr,
            2,
            1,
            parameter_domain=((10.0, 2.0), (20.0, 8.0)),
        )
        s = nurbs_patch_samples_from_patches(
            (rs,), quadrature_points_per_span=4, dtype=jnp.float64
        )
        assert s.patch_measure is not None and s.patch_centroids is not None
        return s.patch_measure, s.patch_centroids

    m1_j, c1_j = jit_pack_1d(jnp.asarray(cp_1d), jnp.asarray(w_1d), jnp.asarray(knots_1d))
    m2_j, c2_j = jit_pack_2d(
        jnp.asarray(cp_2d),
        jnp.asarray(w_2d),
        jnp.asarray(knots_u),
        jnp.asarray(knots_v),
    )
    assert eager_1d.patch_measure is not None and eager_1d.patch_centroids is not None
    assert eager_2d.patch_measure is not None and eager_2d.patch_centroids is not None
    np.testing.assert_allclose(m1_j, eager_1d.patch_measure, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(c1_j, eager_1d.patch_centroids, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(m2_j, eager_2d.patch_measure, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(c2_j, eager_2d.patch_centroids, rtol=1.0e-12, atol=1.0e-12)

    # Gradient w.r.t. control points on multi-span repeated-knot patch stays finite.
    grad_cp = jax.grad(
        lambda c: jnp.sum(
            jit_pack_2d(c, jnp.asarray(w_2d), jnp.asarray(knots_u), jnp.asarray(knots_v))[
                0
            ]
        )
    )(jnp.asarray(cp_2d))
    assert bool(jnp.all(jnp.isfinite(grad_cp)))

    # Non-sequence / non-integer max_knots refusals.
    with pytest.raises(TypeError, match="max_knots"):
        # ty: ignore[invalid-argument-type]
        nurbs_patch_samples_from_patches((curve_host,), max_knots=3.5)
    with pytest.raises(TypeError, match="max_knots"):
        # ty: ignore[invalid-argument-type]
        nurbs_patch_samples_from_patches((curve_host,), max_knots="bad")


def test_split_without_pool_indices_and_singular_3d_gram_grad() -> None:
    # 1. prepare_nurbs_patch_split(atlas.patches, ...) lacks parent_pool_indices,
    #    yet nurbs_patch_samples_from_split must work seamlessly with UntrimmedBRepAtlas.
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    patch_only_split = prepare_nurbs_patch_split(
        atlas.patches, strategy="uniform", splits_u=2, splits_v=1
    )
    assert patch_only_split.parent_pool_indices is None
    samples = nurbs_patch_samples_from_split(patch_only_split, atlas, dtype=jnp.float64)
    assert samples.control_points.shape[0] == 12
    assert samples.patch_measure is not None
    assert np.isclose(float(jnp.sum(samples.patch_measure)), 22.0, rtol=1.0e-10)

    @jax.jit
    def pool_area(pool: Array) -> Array:
        out = nurbs_patch_samples_from_split(
            patch_only_split, atlas, homogeneous_pool=pool, dtype=jnp.float64
        )
        assert out.patch_measure is not None
        return jnp.sum(out.patch_measure)

    g_pool = jax.grad(pool_area)(atlas.homogeneous_pool)
    assert bool(jnp.all(jnp.isfinite(g_pool)))
    assert float(jnp.linalg.norm(g_pool)) > 0.0

    # 2. Singular 3x3 Gram matrix (3D volume in 4D ambient space with collapsed 3rd axis)
    #    must produce finite zero measure and finite reverse-mode gradients (no NaN det VJP).
    grid = BSplineGrid(_KNOTS_DEG1, 1)
    basis3d = TensorSplineBasisSpec((grid, grid, grid))
    xs = np.asarray([0.0, 1.0], dtype=np.float64)
    ys = np.asarray([0.0, 1.0], dtype=np.float64)
    zs = np.asarray(
        [0.0, 0.0], dtype=np.float64
    )  # collapsed -> rank-2 tangents -> det(G)=0
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    cp_4d = jnp.asarray(
        np.stack((xx, yy, zz, np.zeros_like(xx)), axis=-1), dtype=jnp.float64
    )
    w_3d = jnp.ones((2, 2, 2), dtype=jnp.float64)

    def vol_measure(cp_arr: Array) -> Array:
        vol = TensorNURBSVolume("collapsed", basis3d, NURBSGeometryState(cp_arr, w_3d))
        packed = nurbs_patch_samples_from_patches((vol,), dtype=jnp.float64)
        assert packed.patch_measure is not None
        return jnp.sum(packed.patch_measure)

    val, grad = jax.value_and_grad(vol_measure)(cp_4d)
    assert float(val) == 0.0
    assert bool(jnp.all(jnp.isfinite(grad)))


@dataclass(frozen=True)
class _BoxEvaluatorFixture:
    atlas: UntrimmedBRepAtlas
    model: BRepModel
    compiled: CompiledGeometry
    parameterization: DesignParameterization
    quadrature: NURBSQuadraturePlan
    operator: CANTO
    functional: AerodynamicCADSurfaceFunctional
    surface_query: OperatorQuerySpec


@pytest.fixture(scope="module")
def box_evaluator_fixture() -> _BoxEvaluatorFixture:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    box_model = atlas.to_brep_model()
    qplan = prepare_nurbs_quadrature(atlas, order=2)
    compiled = FixedTopologyBRepSource(
        box_model,
        parameter_map=UntrimmedAtlasParameterMap(atlas, active_faces=(0,)),
        quadrature_plan=qplan,
    ).compile()
    parameterization = DesignParameterization(compiled.state)
    canto = _make_compact_canto(seed=5)
    aero_ref = _make_aero_ref(reference_area=2.0, reference_length=1.0)
    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=None,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    surface_query = OperatorQuerySpec(
        "surface",
        geometry_kind="point_cloud",
        coordinate_components=("x", "y", "z"),
        coordinate_dimensions=(units.LENGTH, units.LENGTH, units.LENGTH),
    )

    return _BoxEvaluatorFixture(
        atlas,
        box_model,
        compiled,
        parameterization,
        qplan,
        canto,
        functional,
        surface_query,
    )


def test_moving_cad_query_refuses_fixed_trained_fingerprint(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    canto = case.operator
    task = OperatorTask(
        "box-surface-aero",
        revision="1",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "geometry",
                channels=0,
                role="source",
                source_name="geometry",
                representation="geometry",
            ),
            OperatorFieldSpec(
                "surface",
                channels=4,
                role="target",
                query_name="surface",
                dimension=units.DIMENSIONLESS,
            ),
        ),
        queries=(case.surface_query,),
    )
    port = task.field_by_name["surface"].value_port()
    fixed_fp_trained = TrainedOperator(
        canto,
        task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"surface": port},
        port_mapping=PortMapping(outputs=((port.port_id, port.port_id),)),
        fixed_query_fingerprints={"surface": "0" * 64},
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64", compute_dtype="float64"
        ),
    )
    with pytest.raises(ValueError, match="fixed_query_fingerprint"):
        CADSurrogateDesignEvaluator(
            fixed_fp_trained,
            case.compiled,
            case.parameterization,
            case.quadrature,
            case.functional,
            geometry_input_name="geometry",
            surface_query_name="surface",
        )


def test_cad_evaluator_refuses_unbound_trained_geometry_input(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    canto = case.operator
    wrong_task = OperatorTask(
        "wrong-input-name",
        revision="1",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "wrong_geo",
                channels=0,
                role="source",
                source_name="wrong_geo",
                representation="geometry",
            ),
            OperatorFieldSpec(
                "surface",
                channels=4,
                role="target",
                query_name="surface",
                dimension=units.DIMENSIONLESS,
            ),
        ),
        queries=(case.surface_query,),
    )
    wrong_port = wrong_task.field_by_name["surface"].value_port()
    wrong_trained = TrainedOperator(
        canto,
        wrong_task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"surface": wrong_port},
        port_mapping=PortMapping(outputs=((wrong_port.port_id, wrong_port.port_id),)),
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64", compute_dtype="float64"
        ),
    )
    with pytest.raises((ValueError, KeyError)):
        CADSurrogateDesignEvaluator(
            wrong_trained,
            case.compiled,
            case.parameterization,
            case.quadrature,
            case.functional,
            geometry_input_name="geometry",
            surface_query_name="surface",
        )


def test_surface_volume_and_cad_evaluator_refuse_flipped_orientation(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    box_model = case.model
    qplan = case.quadrature
    flipped_orient = -np.ones((len(box_model.patches),), dtype=np.float64)
    flipped_model = assemble_brep_model(
        box_model.geometry,
        box_model.patches,
        box_model.parameter_bounds,
        flipped_orient,
        box_model.physical_tags,
        coordinate_contract=_SI,
        source_id="flipped-box",
        tessellation=BRepTessellationPolicy(linear_deflection=0.5),
    )
    flipped_compiled = FixedTopologyBRepSource(flipped_model).compile()
    flipped_param = DesignParameterization(flipped_compiled.state)
    with pytest.raises(ValueError, match="orientation == \\+1"):
        DesignConstraintSystem(flipped_compiled, (SurfaceVolumeLowerBound(1.0, qplan),))
    with pytest.raises(ValueError, match="orientation == \\+1"):
        CADSurrogateDesignEvaluator(
            case.operator,
            flipped_compiled,
            flipped_param,
            qplan,
            case.functional,
            geometry_input_name="geometry",
            surface_query_name="surface",
        )


def test_surface_volume_requires_a_brep_and_matching_quad_patch_count(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    qplan = case.quadrature
    sphere = Sphere((0.0, 0.0, 0.0), 1.0, feature_id="ball").compile()
    with pytest.raises(TypeError, match="BRepBoundaryMap"):
        DesignConstraintSystem(sphere, (SurfaceVolumeLowerBound(1.0, qplan),))
    qplan_one = prepare_nurbs_quadrature((case.atlas.patches[0],), order=2)
    with pytest.raises(ValueError, match="patch count"):
        DesignConstraintSystem(case.compiled, (SurfaceVolumeLowerBound(1.0, qplan_one),))


def test_clearance_signed_margins_are_negative_for_feasible_sphere_points() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 1.0, feature_id="ball").compile()
    int_c = InteriorClearance(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64), clearance=0.2, scale=1.0
    )
    ext_c = ExteriorClearance(
        jnp.asarray([[2.0, 0.0, 0.0]], dtype=jnp.float64), clearance=0.3, scale=1.0
    )
    int_margin = int_c.signed_margin(sphere.kernel, sphere.schema, sphere.state)
    ext_margin = ext_c.signed_margin(sphere.kernel, sphere.schema, sphere.state)
    np.testing.assert_allclose(int_margin, np.asarray([-0.8]), atol=1.0e-12)
    np.testing.assert_allclose(ext_margin, np.asarray([-0.7]), atol=1.0e-12)


def test_cad_evaluator_routes_clearance_to_inequalities(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    box_model = case.model
    tessellated_box_model = assemble_brep_model(
        box_model.geometry,
        box_model.patches,
        box_model.parameter_bounds,
        box_model.orientation,
        box_model.physical_tags,
        coordinate_contract=_SI,
        source_id="tessellated-box",
        tessellation=BRepTessellationPolicy(linear_deflection=0.5),
    )
    compiled_with_sdf = FixedTopologyBRepSource(tessellated_box_model).compile()
    param_sdf = DesignParameterization(compiled_with_sdf.state)
    box_int = InteriorClearance(
        jnp.asarray([[0.5, 1.0, 1.5]], dtype=jnp.float64), clearance=0.1, scale=1.0
    )
    box_ext = ExteriorClearance(
        jnp.asarray([[3.0, 1.0, 1.5]], dtype=jnp.float64), clearance=0.2, scale=1.0
    )
    ev_clr = CADSurrogateDesignEvaluator(
        case.operator,
        compiled_with_sdf,
        param_sdf,
        case.quadrature,
        case.functional,
        geometric_constraints=(box_int, box_ext),
        geometry_input_name="geometry",
        surface_query_name="surface",
    )
    out_clr = ev_clr.evaluate(param_sdf.initial_coordinates)
    assert out_clr.equalities.shape == (0,)
    assert out_clr.inequalities.shape == (2,)
    assert float(out_clr.inequalities[0]) < 0.0
    assert float(out_clr.inequalities[1]) < 0.0

    # 6. Identifier validation (TypeError for non-str, ValueError for empty/whitespace).
    with pytest.raises(TypeError, match="problem_id"):
        ev_clr.minimization_problem(problem_id=123)
    with pytest.raises(ValueError, match="problem_id"):
        ev_clr.minimization_problem(problem_id=" ")


def test_cad_evaluator_requires_a_string_geometry_input_name(
    box_evaluator_fixture: _BoxEvaluatorFixture,
) -> None:
    case = box_evaluator_fixture
    with pytest.raises(TypeError, match="geometry_input_name"):
        CADSurrogateDesignEvaluator(
            case.operator,
            case.compiled,
            case.parameterization,
            case.quadrature,
            case.functional,
            geometry_input_name=99,
        )


@pytest.fixture(scope="module")
def strict_jax_untrimmed_box_bundle() -> tuple[Any, Any, Any, Any, Any, Any]:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 1.5), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    qplan = prepare_nurbs_quadrature(atlas, order=2)
    split_plan = prepare_nurbs_patch_split(
        atlas, strategy="uniform", splits_u=2, splits_v=1
    )
    box_model = atlas.to_brep_model()
    compiled = FixedTopologyBRepSource(
        box_model,
        parameter_map=UntrimmedAtlasParameterMap(atlas, active_faces=(0,)),
        quadrature_plan=qplan,
    ).compile()
    parameterization = DesignParameterization(compiled.state)
    return atlas, qplan, split_plan, compiled, parameterization, _make_compact_canto(11)


@pytest.mark.strict_jax
def test_nurbs_bridges_constraints_and_evaluator_strict_jax(
    strict_jax_untrimmed_box_bundle: tuple[Any, Any, Any, Any, Any, Any],
) -> None:
    atlas, qplan, split_plan, compiled, parameterization, canto = (
        strict_jax_untrimmed_box_bundle
    )

    # Verify float32 and float64 packing under strict_jax (zero unintended dtype promotions).
    for dtype in (jnp.float32, jnp.float64):
        s_patches = nurbs_patch_samples_from_patches(atlas.patches, dtype=dtype)
        assert s_patches.control_points.dtype == dtype
        assert s_patches.patch_measure is not None
        assert s_patches.patch_measure.dtype == dtype

        s_atlas = nurbs_patch_samples_from_untrimmed_atlas(
            atlas, quadrature_plan=qplan, dtype=dtype
        )
        assert s_atlas.control_points.dtype == dtype
        s_split = nurbs_patch_samples_from_split(split_plan, atlas, dtype=dtype)
        assert s_split.control_points.dtype == dtype

    # Verify Surface* constraints and CADSurrogateDesignEvaluator under strict_jax + jit + grad.
    aero_ref = _make_aero_ref(reference_area=2.0, reference_length=1.0)
    functional = AerodynamicCADSurfaceFunctional(
        aero_ref,
        maximum_lift=0.5,
        pressure_field_name="surface",
        viscous_field_name="surface",
    )
    evaluator = CADSurrogateDesignEvaluator(
        canto,
        compiled,
        parameterization,
        qplan,
        functional,
        surface_split=split_plan,
        surface_anchor_input_name=None,
        geometric_constraints=(
            SurfaceVolumeLowerBound(2.0, qplan, scale=2.0),
            SurfaceRegularityLowerBound(0.1, qplan, scale=1.0),
            SurfaceCurvatureUpperBound(10.0, qplan, kind="principal", scale=10.0),
        ),
        geometry_input_name="geometry",
        surface_query_name="surface",
    )

    @jax.jit
    def total_loss(z: Array) -> Array:
        ev = evaluator.evaluate(z)
        return ev.objective + 0.01 * jnp.sum(ev.inequalities**2)

    z0 = parameterization.initial_coordinates
    loss_val, loss_grad = jax.value_and_grad(total_loss)(z0)
    assert loss_val.dtype == jnp.float64
    assert loss_grad.dtype == jnp.float64
    assert bool(jnp.isfinite(loss_val))
    assert bool(jnp.all(jnp.isfinite(loss_grad)))
