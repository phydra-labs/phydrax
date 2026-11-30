#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Domain-generic CAD surrogate inverse design evaluator and post-design certification."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._bounds import Bounds
from ..._doc import DOC_KEY0
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import ExplicitFreeze, NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    optional_identifier,
    positive_integer,
)
from ...nn._keys import EvalKey
from ...nn.operator.architectures.attention._canto import CANTO
from ...nn.operator.data import (
    FunctionSamples,
    OperatorBatch,
    OperatorInputSamples,
    OperatorPrediction,
)
from ...nn.operator.training._trained_operator import TrainedOperator
from ...optim._anchored_target import AnchoredResponseModel
from ...optim._iterative._types import MinimizationProblem, NonlinearConstraint
from ...typing import checked, parse
from .._bernstein_interval import (
    IntervalVec3,
    iv_vec3_const,
    iv_vec3_dot,
    iv_vec3_scale,
)
from .._capabilities import GeometryCapability
from .._contracts import CompiledGeometry
from .._rational import binary64_norm
from ..brep._bspline_embedding import (
    _aabb_disjoint,
    _cone_separate_shared_corner,
    _cone_separate_shared_edge,
    _EmbeddingTile,
    _exact_scalar_to_fraction,
    _initial_overlapping_tile_pairs,
    _interval_cross_norm_lower,
    _make_embedding_tile,
    _probe_non_adjacent_crossing,
    _split_embedding_tile,
    _tile_pair_adjacency,
    certify_surface_regularity,
)
from ..brep._constructors import assemble_brep_model
from ..brep._differentiable import (
    _FixedTopologyBRepKernel,
    _RealizedBSplineSurfacePatch,
)
from ..brep._measure import brep_mass_properties, BRepMassProperties
from ..brep._model import BRepBoundaryMap, BRepModel
from ..brep._nurbs_quadrature import (
    NURBSQuadraturePlan,
    NURBSQuadratureState,
    PreparedNURBSPatchSplit,
)
from ..brep._patches import AbstractSurfacePatch, BSplineSurfacePatch, ExactLineCurve
from ..operator import (
    _pack_nurbs_patches,
    _unpack_nurbs_patch,
    nurbs_patch_samples_from_split,
)
from ._constraints import (
    _guard_nurbs_patches_orientation,
    _require_outward_nurbs_orientation,
    AbstractDesignConstraint,
    DesignConstraintSystem,
    ExteriorClearance,
    InteriorClearance,
    SurfaceCurvatureUpperBound,
    SurfaceRegularityLowerBound,
    SurfaceVolumeLowerBound,
)
from ._qualification import DerivativeTier, DesignQualificationEvidence
from ._reduced import DesignParameterization
from ._schema import DesignState


type AnchoredCorrectionKind = Literal["additive", "multiplicative"]


@final
class _FrozenCADSurrogate(StrictModule, ExplicitFreeze):
    """Explicitly frozen surrogate holder preventing design gradients into model weights."""

    model: TrainedOperator | CANTO

    @checked
    def __init__(self, model: TrainedOperator | CANTO, /) -> None:
        self.model = model


def _stop_gradient_tree[T](tree: T, /) -> T:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _extract_nurbs_surface_patches(
    patches: Sequence[AbstractSurfacePatch], /
) -> tuple[BSplineSurfacePatch | _RealizedBSplineSurfacePatch, ...]:
    nurbs: list[BSplineSurfacePatch | _RealizedBSplineSurfacePatch] = []
    for patch in patches:
        if not isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
            raise TypeError(
                "CADSurrogateDesignEvaluator requires BSplineSurfacePatch or realized "
                f"NURBS surface patches; got {type(patch).__name__}."
            )
        nurbs.append(patch)
    return tuple(nurbs)


def _validate_reference_nurbs_atlas(
    geometry: CompiledGeometry,
    reference_state: DesignState,
    quadrature: NURBSQuadraturePlan,
    /,
) -> None:
    atlas = geometry.kernel.boundary_atlas(reference_state)
    if not isinstance(atlas.mapping, BRepBoundaryMap):
        raise TypeError(
            "CADSurrogateDesignEvaluator requires a BRepBoundaryMap boundary atlas."
        )
    patches = _extract_nurbs_surface_patches(atlas.mapping.patches)
    if len(patches) != quadrature.num_patches:
        raise ValueError(
            "CADSurrogateDesignEvaluator quadrature patch count "
            f"({quadrature.num_patches}) must match geometry patch count ({len(patches)})."
        )
    _require_outward_nurbs_orientation(atlas.orientation)


@final
class CADSurrogateEvaluation(StrictModule, NonTrainableState):
    """Differentiable evaluation of a CAD geometry and surrogate functional at one design."""

    coordinates: Array
    state: DesignState
    quadrature_state: NURBSQuadratureState
    prediction: OperatorPrediction
    objective: Array
    equalities: Array
    inequalities: Array
    valid: Array

    @checked
    def __init__(
        self,
        *,
        coordinates: ArrayLike,
        state: DesignState,
        quadrature_state: NURBSQuadratureState,
        prediction: OperatorPrediction,
        objective: ArrayLike,
        equalities: ArrayLike,
        inequalities: ArrayLike,
        valid: ArrayLike,
    ) -> None:
        coords_ = jnp.asarray(coordinates, dtype=jnp.float64)
        obj_ = jnp.asarray(objective, dtype=jnp.float64)
        eq_ = jnp.asarray(equalities, dtype=jnp.float64)
        ineq_ = jnp.asarray(inequalities, dtype=jnp.float64)
        valid_ = jnp.asarray(valid, dtype=jnp.bool_)
        if coords_.ndim != 1:
            raise ValueError("CADSurrogateEvaluation coordinates must be 1D.")
        if obj_.ndim != 0:
            raise ValueError("CADSurrogateEvaluation objective must be scalar.")
        if eq_.ndim != 1:
            raise ValueError("CADSurrogateEvaluation equalities must be 1D.")
        if ineq_.ndim != 1:
            raise ValueError("CADSurrogateEvaluation inequalities must be 1D.")
        if valid_.ndim != 0:
            raise ValueError("CADSurrogateEvaluation valid must be a Boolean scalar.")
        self.coordinates = coords_
        self.state = state
        self.quadrature_state = quadrature_state
        self.prediction = prediction
        self.objective = obj_
        self.equalities = eq_
        self.inequalities = ineq_
        self.valid = valid_


@final
class _CADSurrogateObjective(StrictModule):
    evaluator: CADSurrogateDesignEvaluator
    key: EvalKey

    def __call__(self, coordinates: Array, args: Any = None, /) -> Array:
        del args
        return self.evaluator.evaluate(coordinates, key=self.key).objective


@final
class _CADSurrogateEqualities(StrictModule):
    evaluator: CADSurrogateDesignEvaluator
    key: EvalKey

    def __call__(self, coordinates: Array, args: Any = None, /) -> Array:
        del args
        return self.evaluator.evaluate(coordinates, key=self.key).equalities


@final
class _CADSurrogateInequalities(StrictModule):
    evaluator: CADSurrogateDesignEvaluator
    key: EvalKey

    def __call__(self, coordinates: Array, args: Any = None, /) -> Array:
        del args
        return self.evaluator.evaluate(coordinates, key=self.key).inequalities


@final
class _CADAnchoredResponsePredictor(StrictModule):
    evaluator: CADSurrogateDesignEvaluator
    response_extractor: StrictModule | None
    key: EvalKey

    def __call__(
        self, coordinates: Array, args: Any = None, /
    ) -> tuple[Array, Array, dict[str, Array]]:
        del args
        evaluation = self.evaluator.evaluate(coordinates, key=self.key)
        extractor = self.response_extractor
        if extractor is None:
            values = jnp.atleast_1d(evaluation.objective)
        else:
            if not callable(extractor):
                raise TypeError("response_extractor must be a callable StrictModule.")
            raw = extractor(evaluation)
            values = jnp.atleast_1d(jnp.asarray(raw, dtype=jnp.float64)).reshape((-1,))
        valid = evaluation.valid & jnp.all(jnp.isfinite(values))
        evidence = {
            "objective": evaluation.objective,
            "surface_area": evaluation.quadrature_state.surface_area,
            "enclosed_volume": evaluation.quadrature_state.enclosed_volume,
            "minimum_jacobian": evaluation.quadrature_state.minimum_jacobian,
        }
        return values, valid, evidence


@final
class CADSurrogateDesignEvaluator(StrictModule):
    """End-to-end differentiable evaluator coupling parametric CAD, NURBS quadrature, and a frozen operator."""

    frozen_surrogate: _FrozenCADSurrogate
    geometry: CompiledGeometry
    parameterization: DesignParameterization
    quadrature: NURBSQuadraturePlan
    surface_split: PreparedNURBSPatchSplit | None
    volume_anchors: FunctionSamples | None
    global_condition: FunctionSamples | None
    functional: StrictModule
    geometric_constraints: tuple[AbstractDesignConstraint, ...]
    geometry_input_name: str = eqx.field(static=True)
    surface_anchor_input_name: str | None = eqx.field(static=True)
    volume_anchor_input_name: str | None = eqx.field(static=True)
    global_condition_input_name: str | None = eqx.field(static=True)
    surface_query_name: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        surrogate: TrainedOperator | CANTO,
        geometry: CompiledGeometry,
        parameterization: DesignParameterization,
        quadrature: NURBSQuadraturePlan,
        functional: StrictModule,
        *,
        surface_split: PreparedNURBSPatchSplit | None = None,
        volume_anchors: FunctionSamples | None = None,
        global_condition: FunctionSamples | None = None,
        geometric_constraints: Sequence[AbstractDesignConstraint] = (),
        geometry_input_name: str = "geometry",
        surface_anchor_input_name: str | None = "surface_anchors",
        volume_anchor_input_name: str | None = "volume_anchors",
        global_condition_input_name: str | None = None,
        surface_query_name: str = "surface",
    ) -> None:
        if not callable(functional):
            raise TypeError("functional must be a callable StrictModule.")
        if parameterization.reference.schema != geometry.schema:
            raise ValueError(
                "parameterization reference schema must match geometry.schema."
            )
        geometry.require(GeometryCapability.BOUNDARY_ATLAS)
        _validate_reference_nurbs_atlas(geometry, parameterization.reference, quadrature)
        constraints_ = tuple(geometric_constraints)
        if any(not isinstance(item, AbstractDesignConstraint) for item in constraints_):
            raise TypeError(
                "geometric_constraints must contain AbstractDesignConstraint instances."
            )
        if constraints_:
            DesignConstraintSystem._validate_constraints(geometry, constraints_)

        geo_name = canonical_identifier(geometry_input_name, "geometry_input_name")
        surf_anchor_name = optional_identifier(
            surface_anchor_input_name, "surface_anchor_input_name"
        )
        vol_anchor_name = optional_identifier(
            volume_anchor_input_name, "volume_anchor_input_name"
        )
        glob_cond_name = optional_identifier(
            global_condition_input_name, "global_condition_input_name"
        )
        query_name = canonical_identifier(surface_query_name, "surface_query_name")
        if volume_anchors is not None and vol_anchor_name is None:
            raise ValueError(
                "volume_anchor_input_name must be provided when volume_anchors is set."
            )
        if global_condition is not None and glob_cond_name is None:
            raise ValueError(
                "global_condition_input_name must be provided when global_condition is set."
            )

        self.frozen_surrogate = _FrozenCADSurrogate(surrogate)
        self.geometry = geometry
        self.parameterization = parameterization
        self.quadrature = quadrature
        self.surface_split = surface_split
        self.volume_anchors = volume_anchors
        self.global_condition = global_condition
        self.functional = functional
        self.geometric_constraints = constraints_
        self.geometry_input_name = geo_name
        self.surface_anchor_input_name = surf_anchor_name
        self.volume_anchor_input_name = vol_anchor_name
        self.global_condition_input_name = glob_cond_name
        self.surface_query_name = query_name

        if isinstance(surrogate, TrainedOperator):
            self._validate_trained_surrogate(surrogate)

    def _validate_trained_surrogate(self, surrogate: TrainedOperator, /) -> None:
        if self.surface_query_name in surrogate.fixed_query_fingerprints:
            raise ValueError(
                "CADSurrogateDesignEvaluator cannot use a TrainedOperator with a "
                "fixed_query_fingerprint on the moving CAD surface query."
            )
        nurbs_patches = self._realize_nurbs_patches(self.parameterization.reference)
        q_state = self.quadrature.evaluate(nurbs_patches, compute_curvatures=False)
        initial_batch = self._build_operator_batch(nurbs_patches, q_state)
        surrogate.prepare(initial_batch)

    @property
    def surrogate(self) -> TrainedOperator | CANTO:
        """Return the underlying frozen surrogate operator."""
        return self.frozen_surrogate.model

    def _realize_nurbs_patches(
        self, state: DesignState, /
    ) -> tuple[BSplineSurfacePatch | _RealizedBSplineSurfacePatch, ...]:
        kernel = self.geometry.kernel
        if isinstance(kernel, _FixedTopologyBRepKernel):
            realization = kernel.realize(state)
            patches = _extract_nurbs_surface_patches(realization.patches)
            return _guard_nurbs_patches_orientation(
                patches, realization.atlas.orientation
            )
        atlas = kernel.boundary_atlas(state)
        if not isinstance(atlas.mapping, BRepBoundaryMap):
            raise TypeError(
                "CADSurrogateDesignEvaluator requires a BRepBoundaryMap boundary atlas."
            )
        patches = _extract_nurbs_surface_patches(atlas.mapping.patches)
        return _guard_nurbs_patches_orientation(patches, atlas.orientation)

    def _build_operator_batch(
        self,
        nurbs_patches: tuple[BSplineSurfacePatch | _RealizedBSplineSurfacePatch, ...],
        quadrature_state: NURBSQuadratureState,
        /,
    ) -> OperatorBatch:
        needs_base = self.surface_split is None or (
            self.surface_anchor_input_name is not None
            and self.surface_anchor_input_name != self.geometry_input_name
        )
        base_samples: OperatorInputSamples | None = None
        if needs_base:
            unpacked = tuple(_unpack_nurbs_patch(patch) for patch in nurbs_patches)
            base_samples = _pack_nurbs_patches(
                unpacked,
                precomputed_measure=quadrature_state.patch_areas,
                precomputed_centroids=quadrature_state.patch_centroids,
            )

        inputs: dict[str, OperatorInputSamples] = {}
        if self.surface_split is not None:
            split_samples = nurbs_patch_samples_from_split(
                self.surface_split, nurbs_patches
            )
            if (
                self.surface_anchor_input_name is None
                or self.surface_anchor_input_name == self.geometry_input_name
            ):
                inputs[self.geometry_input_name] = split_samples
            else:
                if base_samples is None:
                    raise RuntimeError("base_samples must be populated.")
                inputs[self.geometry_input_name] = base_samples
                inputs[self.surface_anchor_input_name] = split_samples
        else:
            if base_samples is None:
                raise RuntimeError("base_samples must be populated.")
            inputs[self.geometry_input_name] = base_samples

        if self.volume_anchors is not None:
            if self.volume_anchor_input_name is None:
                raise RuntimeError("volume_anchor_input_name cannot be None.")
            inputs[self.volume_anchor_input_name] = self.volume_anchors
        if self.global_condition is not None:
            if self.global_condition_input_name is None:
                raise RuntimeError("global_condition_input_name cannot be None.")
            inputs[self.global_condition_input_name] = self.global_condition

        surface_query = FunctionSamples(
            values=None,
            coordinates=quadrature_state.coordinates,
            quadrature_weights=quadrature_state.area_weights,
            mask=self.quadrature.active_mask,
        )
        return OperatorBatch(
            inputs=inputs,
            queries={self.surface_query_name: surface_query},
        )

    def _predict_surrogate(
        self, batch: OperatorBatch, /, *, key: EvalKey
    ) -> OperatorPrediction:
        frozen_model = _stop_gradient_tree(self.frozen_surrogate.model)
        if isinstance(frozen_model, TrainedOperator):
            prepared = frozen_model.prepare_prevalidated(batch)
            return frozen_model.predict_prepared(prepared, key=key)
        return frozen_model.evaluate(batch, key=key)

    def _evaluate_functional_outputs(
        self,
        quadrature_state: NURBSQuadratureState,
        prediction: OperatorPrediction,
        state: DesignState,
        /,
    ) -> tuple[Array, Array, Array]:
        functional = self.functional
        if not callable(functional):
            raise TypeError("functional must be a callable StrictModule.")
        func_out = functional(quadrature_state, prediction, state)
        if not isinstance(func_out, tuple) or len(func_out) != 3:
            raise TypeError(
                "functional must return a 3-tuple (objective, equalities, inequalities)."
            )
        raw_obj, raw_eq, raw_ineq = func_out
        objective = jnp.asarray(raw_obj, dtype=jnp.float64)
        if objective.ndim != 0:
            raise ValueError(
                f"functional objective must be a scalar; got shape {objective.shape}."
            )
        return (
            objective,
            jnp.asarray(raw_eq, dtype=jnp.float64).reshape((-1,)),
            jnp.asarray(raw_ineq, dtype=jnp.float64).reshape((-1,)),
        )

    def _evaluate_geometric_constraints(
        self,
        state: DesignState,
        quadrature_state: NURBSQuadratureState,
        /,
    ) -> tuple[list[Array], list[Array]]:
        eq_parts: list[Array] = []
        ineq_parts: list[Array] = []
        for constraint in self.geometric_constraints:
            if isinstance(
                constraint,
                (
                    SurfaceVolumeLowerBound,
                    SurfaceRegularityLowerBound,
                    SurfaceCurvatureUpperBound,
                ),
            ):
                if constraint.quadrature.plan_id == self.quadrature.plan_id:
                    margin = constraint._signed_margin_from_quadrature(quadrature_state)
                else:
                    margin = constraint.signed_margin(
                        self.geometry.kernel, self.geometry.schema, state
                    )
                ineq_parts.append(jnp.atleast_1d(margin).reshape((-1,)))
            elif isinstance(constraint, (InteriorClearance, ExteriorClearance)):
                margin = constraint.signed_margin(
                    self.geometry.kernel, self.geometry.schema, state
                )
                ineq_parts.append(jnp.atleast_1d(margin).reshape((-1,)))
            else:
                residual = constraint.residual(
                    self.geometry.kernel, self.geometry.schema, state
                )
                eq_parts.append(jnp.atleast_1d(residual).reshape((-1,)))
        return eq_parts, ineq_parts

    def evaluate(
        self,
        coordinates: ArrayLike,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> CADSurrogateEvaluation:
        """Evaluate realized NURBS quadrature, frozen surrogate prediction, and design functionals."""
        coords = jnp.asarray(coordinates, dtype=jnp.float64)
        state = self.parameterization.expand(coords)
        nurbs_patches = self._realize_nurbs_patches(state)

        needs_curvatures = any(
            isinstance(constraint, SurfaceCurvatureUpperBound)
            and constraint.quadrature.plan_id == self.quadrature.plan_id
            for constraint in self.geometric_constraints
        )
        quadrature_state = self.quadrature.evaluate(
            nurbs_patches, compute_curvatures=needs_curvatures
        )
        batch = self._build_operator_batch(nurbs_patches, quadrature_state)
        prediction = self._predict_surrogate(batch, key=key)
        objective, func_eq, func_ineq = self._evaluate_functional_outputs(
            quadrature_state, prediction, state
        )
        geom_eq, geom_ineq = self._evaluate_geometric_constraints(state, quadrature_state)

        equalities = jnp.concatenate([func_eq, *geom_eq], axis=0)
        inequalities = jnp.concatenate([func_ineq, *geom_ineq], axis=0)
        valid = (
            quadrature_state.finite
            & jnp.isfinite(objective)
            & jnp.all(jnp.isfinite(equalities))
            & jnp.all(jnp.isfinite(inequalities))
        )
        return CADSurrogateEvaluation(
            coordinates=coords,
            state=state,
            quadrature_state=quadrature_state,
            prediction=prediction,
            objective=objective,
            equalities=equalities,
            inequalities=inequalities,
            valid=valid,
        )

    def minimization_problem(
        self,
        /,
        *,
        key: EvalKey = DOC_KEY0,
        problem_id: str = "cad-surrogate-design",
    ) -> MinimizationProblem:
        """Build a bounded, smooth constrained ``MinimizationProblem`` for native or SciPy solvers."""
        valid_problem_id = canonical_identifier(problem_id, "problem_id")

        def _constraint_outputs(x: Array) -> tuple[Array, Array]:
            ev = self.evaluate(x, key=key)
            return ev.equalities, ev.inequalities

        eq_shape, ineq_shape = jax.eval_shape(
            _constraint_outputs,
            self.parameterization.initial_coordinates,
        )
        constraints: list[NonlinearConstraint] = []
        if eq_shape.size > 0:
            constraints.append(
                NonlinearConstraint(
                    _CADSurrogateEqualities(self, key),
                    lower=0.0,
                    upper=0.0,
                    constraint_id=f"{valid_problem_id}:equalities",
                )
            )
        if ineq_shape.size > 0:
            constraints.append(
                NonlinearConstraint(
                    _CADSurrogateInequalities(self, key),
                    lower=-jnp.inf,
                    upper=0.0,
                    constraint_id=f"{valid_problem_id}:inequalities",
                )
            )
        return MinimizationProblem(
            _CADSurrogateObjective(self, key),
            bounds=Bounds(
                self.parameterization.lower_bounds,
                self.parameterization.upper_bounds,
            ),
            constraints=tuple(constraints),
            problem_id=valid_problem_id,
        )

    def anchored_response_model(
        self,
        /,
        *,
        response_extractor: StrictModule | None = None,
        correction: AnchoredCorrectionKind = "additive",
        minimum_denominator: ArrayLike | None = None,
        key: EvalKey = DOC_KEY0,
    ) -> AnchoredResponseModel:
        """Expose this evaluator as a differentiable ``AnchoredResponseModel`` for trust-region multifidelity solves."""
        parsed_correction = parse(correction, AnchoredCorrectionKind, "correction")
        if response_extractor is not None:
            if not isinstance(response_extractor, StrictModule) or not callable(
                response_extractor
            ):
                raise TypeError(
                    "response_extractor must be a callable StrictModule or None."
                )
        predictor = _CADAnchoredResponsePredictor(
            evaluator=self,
            response_extractor=response_extractor,
            key=key,
        )
        return AnchoredResponseModel(
            predictor,
            correction=parsed_correction,
            minimum_denominator=minimum_denominator,
        )


@final
class CADDesignCertification(StrictModule, NonTrainableState):
    """Post-optimization certified CAD volume, regularity, embedding, and qualification evidence."""

    mass_properties: BRepMassProperties
    regularity_certified: bool = eqx.field(static=True)
    min_certified_jacobian: float = eqx.field(static=True)
    embedding_certified: bool = eqx.field(static=True)
    self_intersection_confirmed: bool = eqx.field(static=True)
    qualification: DesignQualificationEvidence = eqx.field(static=True)
    accepted: bool = eqx.field(static=True)
    reasons: tuple[str, ...] = eqx.field(static=True)


_DEFAULT_MAX_EMBEDDING_PAIRS = 4096

type _PatchDomain = tuple[Fraction, Fraction, Fraction, Fraction]


@dataclass(frozen=True, slots=True)
class _FaceSideSeam:
    """One B-Rep edge lying along one boundary side of a NURBS patch."""

    edge_id: int
    fixed_axis: Literal[0, 1]
    fixed_val: Fraction
    inward_sign: float
    s_start: Fraction
    s_end: Fraction


@dataclass(frozen=True, slots=True)
class _SharedSeam:
    """Matching boundary side seams of two adjacent faces sharing a B-Rep edge."""

    face_a: _FaceSideSeam
    face_b: _FaceSideSeam


@dataclass(frozen=True, slots=True)
class _SharedVertex:
    """One shared topological vertex with exact UV coordinates on both adjacent faces."""

    uv_a: tuple[Fraction, Fraction]
    uv_b: tuple[Fraction, Fraction]


@dataclass(frozen=True, slots=True)
class _FaceBoundaryTopology:
    """Per-face boundary side maps and vertex UV incidences."""

    side_seams_by_edge: dict[int, list[_FaceSideSeam]]
    unclassified_edges: set[int]
    vertex_uvs: dict[int, set[tuple[Fraction, Fraction]]]


def _patch_convex_hull_aabb(
    patch: BSplineSurfacePatch, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(lo, hi)`` control-point AABB when positive weights guarantee convex-hull containment."""
    weights = np.asarray(patch.weights, dtype=np.float64)
    if weights.size == 0 or not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        return None
    ctrl = np.asarray(patch.control_points, dtype=np.float64).reshape((-1, 3))
    if ctrl.size == 0 or not np.all(np.isfinite(ctrl)):
        return None
    return np.min(ctrl, axis=0), np.max(ctrl, axis=0)


def _snap_domain_fraction(value: float, lo: Fraction, hi: Fraction, /) -> Fraction:
    tol = 1.0e-12 * max(1.0, float(hi - lo))
    if abs(value - float(lo)) <= tol:
        return lo
    if abs(value - float(hi)) <= tol:
        return hi
    return Fraction.from_float(value)


def _coedge_uv_endpoints(
    pcurve: Any,
    t0: float,
    t1: float,
    domain: _PatchDomain,
    /,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction], bool]:
    u_lo, u_hi, v_lo, v_hi = domain
    if isinstance(pcurve, ExactLineCurve):
        raw0 = pcurve.evaluate_exact(Fraction.from_float(t0))
        raw1 = pcurve.evaluate_exact(Fraction.from_float(t1))
        if (
            len(raw0) == 2
            and len(raw1) == 2
            and isinstance(raw0[0], Fraction)
            and isinstance(raw0[1], Fraction)
            and isinstance(raw1[0], Fraction)
            and isinstance(raw1[1], Fraction)
        ):
            return (raw0[0], raw0[1]), (raw1[0], raw1[1]), True

    samples = np.asarray(
        pcurve.evaluate(jnp.asarray((t0, 0.5 * (t0 + t1), t1), dtype=jnp.float64)),
        dtype=np.float64,
    )
    uv0 = (
        _snap_domain_fraction(float(samples[0, 0]), u_lo, u_hi),
        _snap_domain_fraction(float(samples[0, 1]), v_lo, v_hi),
    )
    uv1 = (
        _snap_domain_fraction(float(samples[2, 0]), u_lo, u_hi),
        _snap_domain_fraction(float(samples[2, 1]), v_lo, v_hi),
    )
    u_tol = 1.0e-12 * max(1.0, float(u_hi - u_lo))
    v_tol = 1.0e-12 * max(1.0, float(v_hi - v_lo))
    mid_on_u = uv0[0] == uv1[0] and abs(float(samples[1, 0]) - float(uv0[0])) <= u_tol
    mid_on_v = uv0[1] == uv1[1] and abs(float(samples[1, 1]) - float(uv0[1])) <= v_tol
    return uv0, uv1, (mid_on_u or mid_on_v)


def _classify_side_seam(
    edge_id: int,
    uv0: tuple[Fraction, Fraction],
    uv1: tuple[Fraction, Fraction],
    domain: _PatchDomain,
    linear_on_side: bool,
    /,
) -> _FaceSideSeam | None:
    if not linear_on_side:
        return None
    u0, v0 = uv0
    u1, v1 = uv1
    u_lo, u_hi, v_lo, v_hi = domain
    if u0 == u1 == u_lo and v0 != v1:
        return _FaceSideSeam(edge_id, 0, u_lo, 1.0, v0, v1)
    if u0 == u1 == u_hi and v0 != v1:
        return _FaceSideSeam(edge_id, 0, u_hi, -1.0, v0, v1)
    if v0 == v1 == v_lo and u0 != u1:
        return _FaceSideSeam(edge_id, 1, v_lo, 1.0, u0, u1)
    if v0 == v1 == v_hi and u0 != u1:
        return _FaceSideSeam(edge_id, 1, v_hi, -1.0, u0, u1)
    return None


def _extract_face_boundary_topologies(
    model: BRepModel,
    patch_domains: Sequence[_PatchDomain],
    /,
) -> tuple[_FaceBoundaryTopology, ...]:
    geometry = model.geometry
    edge_ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    topologies: list[_FaceBoundaryTopology] = []
    for loops, domain in zip(geometry.face_loops, patch_domains, strict=True):
        side_seams_by_edge: dict[int, list[_FaceSideSeam]] = {}
        unclassified: set[int] = set()
        vertex_uvs: dict[int, set[tuple[Fraction, Fraction]]] = {}
        for loop in loops:
            for coedge in loop:
                eid = geometry.coedge_edges[coedge]
                t0 = float(edge_ranges[eid, 0])
                t1 = float(edge_ranges[eid, 1])
                uv0, uv1, linear_on_side = _coedge_uv_endpoints(
                    geometry.pcurves[coedge], t0, t1, domain
                )
                v0, v1 = geometry.edge_vertices[eid]
                vertex_uvs.setdefault(v0, set()).add(uv0)
                vertex_uvs.setdefault(v1, set()).add(uv1)
                seam = _classify_side_seam(eid, uv0, uv1, domain, linear_on_side)
                if seam is None:
                    unclassified.add(eid)
                else:
                    side_seams_by_edge.setdefault(eid, []).append(seam)
        topologies.append(
            _FaceBoundaryTopology(
                side_seams_by_edge=side_seams_by_edge,
                unclassified_edges=unclassified,
                vertex_uvs=vertex_uvs,
            )
        )
    return tuple(topologies)


def _pair_shared_topology(
    topo_a: _FaceBoundaryTopology,
    topo_b: _FaceBoundaryTopology,
    /,
) -> tuple[tuple[_SharedSeam, ...], tuple[_SharedVertex, ...], bool]:
    edges_a = set(topo_a.side_seams_by_edge) | topo_a.unclassified_edges
    edges_b = set(topo_b.side_seams_by_edge) | topo_b.unclassified_edges
    shared_seams: list[_SharedSeam] = []
    has_unclassified = False
    for eid in sorted(edges_a & edges_b):
        seams_a = topo_a.side_seams_by_edge.get(eid)
        seams_b = topo_b.side_seams_by_edge.get(eid)
        if not seams_a or not seams_b:
            has_unclassified = True
            continue
        for sa in seams_a:
            for sb in seams_b:
                shared_seams.append(_SharedSeam(sa, sb))

    shared_vertices: list[_SharedVertex] = []
    for vid in sorted(set(topo_a.vertex_uvs) & set(topo_b.vertex_uvs)):
        for uv_a in sorted(topo_a.vertex_uvs[vid]):
            for uv_b in sorted(topo_b.vertex_uvs[vid]):
                shared_vertices.append(_SharedVertex(uv_a, uv_b))
    return tuple(shared_seams), tuple(shared_vertices), has_unclassified


def _build_locally_injective_patch_tiles(
    patch: BSplineSurfacePatch,
    patch_idx: int,
    /,
    *,
    max_depth: int,
    max_pairs: int,
) -> tuple[tuple[_EmbeddingTile, ...], _PatchDomain | None, str]:
    prepared = patch.prepare_spans()
    if not prepared.spans:
        return (), None, "Surface patch has an empty parameter domain."

    u_vals = sorted(
        {
            _exact_scalar_to_fraction(b)
            for sp in prepared.spans
            for b in sp.parameter_bounds[0]
        }
    )
    v_vals = sorted(
        {
            _exact_scalar_to_fraction(b)
            for sp in prepared.spans
            for b in sp.parameter_bounds[1]
        }
    )
    domain: _PatchDomain = (u_vals[0], u_vals[-1], v_vals[0], v_vals[-1])
    tiles: list[_EmbeddingTile] = []
    for sp in prepared.spans:
        su0 = _exact_scalar_to_fraction(sp.parameter_bounds[0][0])
        su1 = _exact_scalar_to_fraction(sp.parameter_bounds[0][1])
        sv0 = _exact_scalar_to_fraction(sp.parameter_bounds[1][0])
        sv1 = _exact_scalar_to_fraction(sp.parameter_bounds[1][1])
        if su1 <= su0 or sv1 <= sv0:
            continue
        sub_queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
            ((su0, su1, sv0, sv1, 0),)
        )
        while sub_queue:
            tu0, tu1, tv0, tv1, dep = sub_queue.popleft()
            tile = _make_embedding_tile(patch_idx, sp, tu0, tu1, tv0, tv1, dep)
            if tile is None:
                return (), domain, "Rational patch denominator failed positivity."
            if (
                _interval_cross_norm_lower(tile.du_lo, tile.du_hi, tile.dv_lo, tile.dv_hi)
                > 0.0
            ):
                tiles.append(tile)
                continue
            if dep >= max_depth + 2 or len(tiles) + len(sub_queue) > max_pairs:
                return (
                    (),
                    domain,
                    "Could not partition surface into locally injective tiles.",
                )
            um, vm = (tu0 + tu1) / 2, (tv0 + tv1) / 2
            sub_queue.append((tu0, um, tv0, vm, dep + 1))
            sub_queue.append((um, tu1, tv0, vm, dep + 1))
            sub_queue.append((tu0, um, vm, tv1, dep + 1))
            sub_queue.append((um, tu1, vm, tv1, dep + 1))
    return tuple(tiles), domain, ""


def _subdivide_pair_step(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    pair_queue: deque[tuple[_EmbeddingTile, _EmbeddingTile]],
    max_depth: int,
    /,
) -> str:
    diam_a = float(binary64_norm(a.p_hi - a.p_lo))
    diam_b = float(binary64_norm(b.p_hi - b.p_lo))
    split_first = diam_a >= diam_b and a.depth < max_depth
    if not split_first and b.depth >= max_depth:
        if a.depth < max_depth:
            split_first = True
        else:
            return (
                "Could not certify separation of overlapping surface tiles "
                "within subdivision depth."
            )
    if split_first:
        children = _split_embedding_tile(a)
        if children is None:
            return "Tile subdivision failed denominator positivity."
        for ch in children:
            if not _aabb_disjoint(ch.p_lo, ch.p_hi, b.p_lo, b.p_hi):
                pair_queue.append((ch, b))
        return ""
    children = _split_embedding_tile(b)
    if children is None:
        return "Tile subdivision failed denominator positivity."
    for ch in children:
        if not _aabb_disjoint(a.p_lo, a.p_hi, ch.p_lo, ch.p_hi):
            pair_queue.append((a, ch))
    return ""


def _certify_single_patch_tiles(
    patches: Sequence[BSplineSurfacePatch],
    tiles: Sequence[_EmbeddingTile],
    patch_domains: Sequence[_PatchDomain],
    scale: float,
    /,
    *,
    max_depth: int,
    max_pairs: int,
) -> tuple[bool, bool, str]:
    if len(tiles) < 2:
        return True, False, ""
    pair_queue: deque[tuple[_EmbeddingTile, _EmbeddingTile]] = deque(
        _initial_overlapping_tile_pairs(tiles)
    )
    checked_pairs = 0
    while pair_queue:
        if checked_pairs >= max_pairs:
            return (
                False,
                False,
                "Global non-self-intersection proof exceeded pair budget.",
            )
        a, b = pair_queue.popleft()
        checked_pairs += 1
        if _aabb_disjoint(a.p_lo, a.p_hi, b.p_lo, b.p_hi):
            continue
        adj_kind, sgn_u, sgn_v = _tile_pair_adjacency(
            a,
            b,
            patch_domains,
            num_patches=len(patches),
            closed_u=False,
            closed_v=False,
            strip_chain=False,
        )
        if adj_kind == "u_edge":
            dv_shared = (np.minimum(a.dv_lo, b.dv_lo), np.maximum(a.dv_hi, b.dv_hi))
            if _cone_separate_shared_edge(
                (a.du_lo, a.du_hi), (b.du_lo, b.du_hi), dv_shared
            ):
                continue
        elif adj_kind == "v_edge":
            du_shared = (np.minimum(a.du_lo, b.du_lo), np.maximum(a.du_hi, b.du_hi))
            if _cone_separate_shared_edge(
                (a.dv_lo, a.dv_hi), (b.dv_lo, b.dv_hi), du_shared
            ):
                continue
        elif adj_kind == "corner":
            if _cone_separate_shared_corner(
                (a.du_lo, a.du_hi),
                (b.du_lo, b.du_hi),
                (a.dv_lo, a.dv_hi),
                (b.dv_lo, b.dv_hi),
                sgn_u,
                sgn_v,
            ):
                continue
        elif _probe_non_adjacent_crossing(patches, a, b, scale):
            return (
                False,
                True,
                "Global self-intersection detected within a single surface patch.",
            )
        sub_err = _subdivide_pair_step(a, b, pair_queue, max_depth)
        if sub_err:
            return False, False, sub_err
    return True, False, ""


def _unit_scaled_iv(vec: IntervalVec3, /) -> IntervalVec3 | None:
    mid = 0.5 * (vec[0] + vec[1])
    norm = float(binary64_norm(mid))
    if norm <= 0.0:
        return None
    inv = 1.0 / norm
    return iv_vec3_scale((inv, inv), vec)


def _tile_seam_interval(
    tile: _EmbeddingTile, seam: _FaceSideSeam, /
) -> tuple[Fraction, Fraction, Fraction, Fraction] | None:
    if seam.fixed_axis == 0:
        touches = (
            tile.u0 == seam.fixed_val
            if seam.inward_sign > 0.0
            else tile.u1 == seam.fixed_val
        )
        r0, r1 = tile.v0, tile.v1
    else:
        touches = (
            tile.v0 == seam.fixed_val
            if seam.inward_sign > 0.0
            else tile.v1 == seam.fixed_val
        )
        r0, r1 = tile.u0, tile.u1
    if not touches:
        return None
    span = seam.s_end - seam.s_start
    if span > 0:
        t_full_0 = (r0 - seam.s_start) / span
        t_full_1 = (r1 - seam.s_start) / span
    else:
        t_full_0 = (r1 - seam.s_start) / span
        t_full_1 = (r0 - seam.s_start) / span
    t0 = max(Fraction(0), t_full_0)
    t1 = min(Fraction(1), t_full_1)
    if t0 > t1:
        return None
    return t0, t1, t_full_0, t_full_1


def _tile_inward_and_tangent(
    tile: _EmbeddingTile, seam: _FaceSideSeam, /
) -> tuple[IntervalVec3, IntervalVec3]:
    du = (tile.du_lo, tile.du_hi)
    dv = (tile.dv_lo, tile.dv_hi)
    inward_raw = du if seam.fixed_axis == 0 else dv
    tangent_raw = dv if seam.fixed_axis == 0 else du
    inward = iv_vec3_scale((seam.inward_sign, seam.inward_sign), inward_raw)
    t_sign = 1.0 if seam.s_end > seam.s_start else -1.0
    tangent = iv_vec3_scale((t_sign, t_sign), tangent_raw)
    return inward, tangent


def _seam_point_uv(seam: _FaceSideSeam, t_edge: Fraction, /) -> tuple[Fraction, Fraction]:
    s_val = seam.s_start + t_edge * (seam.s_end - seam.s_start)
    if seam.fixed_axis == 0:
        return seam.fixed_val, s_val
    return s_val, seam.fixed_val


def _verify_positive_halfspace(
    candidate: np.ndarray, vecs: tuple[IntervalVec3, ...], /
) -> bool:
    norm = float(binary64_norm(candidate))
    if norm <= 1.0e-12:
        return False
    c_iv = iv_vec3_const(candidate / norm)
    return all(iv_vec3_dot(c_iv, v)[0] > 0.0 for v in vecs)


def _cone_separate_four_vectors(
    v0: IntervalVec3,
    v1: IntervalVec3,
    v2: IntervalVec3,
    v3: IntervalVec3,
    /,
) -> bool:
    """Certify four interval vectors lie in one strict open half-space."""
    vecs = (v0, v1, v2, v3)
    unit_mids: list[np.ndarray] = []
    for iv in vecs:
        mid = 0.5 * (iv[0] + iv[1])
        norm = float(binary64_norm(mid))
        if norm <= 0.0:
            return False
        unit_mids.append(mid / norm)

    sum_all = unit_mids[0] + unit_mids[1] + unit_mids[2] + unit_mids[3]
    sum_a = unit_mids[0] + unit_mids[1]
    sum_b = unit_mids[2] + unit_mids[3]
    cross_a = np.cross(unit_mids[0], unit_mids[1])
    cross_b = np.cross(unit_mids[2], unit_mids[3])

    candidates: list[np.ndarray] = [sum_all, cross_a, -cross_a, cross_b, -cross_b]
    norm_a = float(binary64_norm(cross_a))
    if norm_a > 1.0e-12:
        na = cross_a / norm_a
        candidates.extend((na + 0.25 * sum_a, -na + 0.25 * sum_a))
    norm_b = float(binary64_norm(cross_b))
    if norm_b > 1.0e-12:
        nb = cross_b / norm_b
        candidates.extend((nb + 0.25 * sum_b, -nb + 0.25 * sum_b))

    for cand in candidates:
        if _verify_positive_halfspace(cand, vecs):
            return True

    # Bounded subgradient refinement to locate a separating half-space normal.
    cur = sum_all
    cur_norm = float(binary64_norm(cur))
    if cur_norm <= 1.0e-12:
        return False
    cur = cur / cur_norm
    for _ in range(8):
        dots = [float(np.dot(cur, u)) for u in unit_mids]
        worst = int(np.argmin(dots))
        nxt = cur + 0.5 * unit_mids[worst]
        nxt_norm = float(binary64_norm(nxt))
        if nxt_norm <= 1.0e-12:
            break
        cur = nxt / nxt_norm
        if _verify_positive_halfspace(cur, vecs):
            return True
    return False


def _try_corner_separation(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    uv_a: tuple[Fraction, Fraction],
    uv_b: tuple[Fraction, Fraction],
    /,
) -> bool:
    if uv_a[0] not in (a.u0, a.u1) or uv_a[1] not in (a.v0, a.v1):
        return False
    if uv_b[0] not in (b.u0, b.u1) or uv_b[1] not in (b.v0, b.v1):
        return False
    sgn_ua = 1.0 if uv_a[0] == a.u0 else -1.0
    sgn_va = 1.0 if uv_a[1] == a.v0 else -1.0
    sgn_ub = 1.0 if uv_b[0] == b.u0 else -1.0
    sgn_vb = 1.0 if uv_b[1] == b.v0 else -1.0
    in_a1 = iv_vec3_scale((sgn_ua, sgn_ua), (a.du_lo, a.du_hi))
    in_a2 = iv_vec3_scale((sgn_va, sgn_va), (a.dv_lo, a.dv_hi))
    neg_in_b1 = iv_vec3_scale((-sgn_ub, -sgn_ub), (b.du_lo, b.du_hi))
    neg_in_b2 = iv_vec3_scale((-sgn_vb, -sgn_vb), (b.dv_lo, b.dv_hi))
    return _cone_separate_four_vectors(in_a1, in_a2, neg_in_b1, neg_in_b2)


def _try_shared_seam_separation(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    seam: _SharedSeam,
    /,
) -> tuple[bool, bool]:
    ia = _tile_seam_interval(a, seam.face_a)
    ib = _tile_seam_interval(b, seam.face_b)
    if ia is None or ib is None:
        return False, False
    ta0, ta1, ta_full_0, ta_full_1 = ia
    tb0, tb1, tb_full_0, tb_full_1 = ib
    ov0, ov1 = max(ta0, tb0), min(ta1, tb1)
    if ov0 > ov1:
        return False, False
    same_side_overshoot = (ta_full_0 < 0 and tb_full_0 < 0) or (
        ta_full_1 > 1 and tb_full_1 > 1
    )
    if not same_side_overshoot:
        in_a, tan_a = _tile_inward_and_tangent(a, seam.face_a)
        in_b, tan_b = _tile_inward_and_tangent(b, seam.face_b)
        neg_in_b = iv_vec3_scale((-1.0, -1.0), in_b)
        ut_a = _unit_scaled_iv(tan_a)
        ut_b = _unit_scaled_iv(tan_b)
        if ut_a is not None and ut_b is not None:
            shared_dir = (
                np.minimum(ut_a[0], ut_b[0]),
                np.maximum(ut_a[1], ut_b[1]),
            )
            if _cone_separate_shared_edge(in_a, neg_in_b, shared_dir):
                return True, True
    if ov0 == ov1 and _try_corner_separation(
        a, b, _seam_point_uv(seam.face_a, ov0), _seam_point_uv(seam.face_b, ov0)
    ):
        return True, True
    return True, False


def _try_separate_adjacent_tile_pair(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    shared_seams: tuple[_SharedSeam, ...],
    shared_vertices: tuple[_SharedVertex, ...],
    /,
) -> tuple[bool, bool]:
    """Return ``(is_topologically_adjacent, is_certified_separated)`` for cross-patch tiles."""
    adjacent = False
    for seam in shared_seams:
        touches, separated = _try_shared_seam_separation(a, b, seam)
        if separated:
            return True, True
        if touches:
            adjacent = True
    for vert in shared_vertices:
        in_a = a.u0 <= vert.uv_a[0] <= a.u1 and a.v0 <= vert.uv_a[1] <= a.v1
        in_b = b.u0 <= vert.uv_b[0] <= b.u1 and b.v0 <= vert.uv_b[1] <= b.v1
        if in_a and in_b:
            adjacent = True
            if _try_corner_separation(a, b, vert.uv_a, vert.uv_b):
                return True, True
    return adjacent, False


def _certify_patch_pair(
    patches: Sequence[BSplineSurfacePatch],
    tiles_i: Sequence[_EmbeddingTile],
    tiles_j: Sequence[_EmbeddingTile],
    shared_seams: tuple[_SharedSeam, ...],
    shared_vertices: tuple[_SharedVertex, ...],
    scale: float,
    /,
    *,
    max_depth: int,
    max_pairs: int,
    is_adjacent_faces: bool,
) -> tuple[bool, bool, str]:
    pair_queue: deque[tuple[_EmbeddingTile, _EmbeddingTile]] = deque(
        (a, b)
        for a in tiles_i
        for b in tiles_j
        if not _aabb_disjoint(a.p_lo, a.p_hi, b.p_lo, b.p_hi)
    )
    checked_pairs = 0
    while pair_queue:
        if checked_pairs >= max_pairs:
            return False, False, "Pairwise embedding proof exceeded pair budget."
        a, b = pair_queue.popleft()
        checked_pairs += 1
        if _aabb_disjoint(a.p_lo, a.p_hi, b.p_lo, b.p_hi):
            continue
        if is_adjacent_faces:
            adjacent, separated = _try_separate_adjacent_tile_pair(
                a, b, shared_seams, shared_vertices
            )
            if separated:
                continue
        else:
            adjacent = False
        if not adjacent and _probe_non_adjacent_crossing(patches, a, b, scale):
            msg = (
                "Global self-intersection detected between adjacent faces in their interiors."
                if is_adjacent_faces
                else "Global self-intersection detected between non-adjacent surface patches."
            )
            return False, True, msg
        sub_err = _subdivide_pair_step(a, b, pair_queue, max_depth)
        if sub_err:
            return False, False, sub_err
    return True, False, ""


def _global_embedding_scale_and_margin(
    aabbs: Sequence[tuple[np.ndarray, np.ndarray] | None], /
) -> tuple[float, float]:
    valid_aabbs = [box for box in aabbs if box is not None]
    if not valid_aabbs:
        return 1.0, 0.0
    global_lo = np.min(np.stack([box[0] for box in valid_aabbs], axis=0), axis=0)
    global_hi = np.max(np.stack([box[1] for box in valid_aabbs], axis=0), axis=0)
    scale = max(1.0, float(np.linalg.norm(global_hi - global_lo)))
    return scale, 1.0e-9 * scale


def _certify_face_pair(
    i: int,
    j: int,
    patches: tuple[BSplineSurfacePatch, ...],
    patch_tiles: Sequence[tuple[_EmbeddingTile, ...]],
    topologies: Sequence[_FaceBoundaryTopology],
    aabbs: Sequence[tuple[np.ndarray, np.ndarray] | None],
    *,
    scale: float,
    margin: float,
    max_depth: int,
    max_pairs: int,
) -> tuple[bool, bool, str]:
    shared_seams, shared_vertices, has_unclassified = _pair_shared_topology(
        topologies[i], topologies[j]
    )
    is_adjacent = bool(shared_seams or shared_vertices or has_unclassified)
    if has_unclassified:
        return (
            False,
            False,
            f"adjacent patches ({i}, {j}) embedding: shared edge does not lie "
            "on patch boundary sides; untrim before certification.",
        )
    if not is_adjacent:
        box_i, box_j = aabbs[i], aabbs[j]
        if box_i is not None and box_j is not None:
            if bool(
                np.any(box_i[1] + margin < box_j[0])
                or np.any(box_j[1] + margin < box_i[0])
            ):
                return True, False, ""
    ok, confirmed, reason = _certify_patch_pair(
        patches,
        patch_tiles[i],
        patch_tiles[j],
        shared_seams,
        shared_vertices,
        scale,
        max_depth=max_depth,
        max_pairs=max_pairs,
        is_adjacent_faces=is_adjacent,
    )
    if ok:
        return True, False, ""
    relation = "adjacent" if is_adjacent else "non-adjacent"
    return (
        False,
        confirmed,
        f"{relation} patches ({i}, {j}) embedding: {reason or 'not certified'}",
    )


def _certify_model_embedding(
    model: BRepModel,
    patches: tuple[BSplineSurfacePatch, ...],
    /,
    *,
    max_depth: int,
) -> tuple[bool, bool, list[str]]:
    reasons: list[str] = []
    all_embedded = True
    self_intersection = False
    max_pairs = _DEFAULT_MAX_EMBEDDING_PAIRS

    aabbs = tuple(_patch_convex_hull_aabb(patch) for patch in patches)
    scale, margin = _global_embedding_scale_and_margin(aabbs)

    patch_tiles: list[tuple[_EmbeddingTile, ...]] = []
    patch_domains: list[_PatchDomain | None] = []
    for idx, patch in enumerate(patches):
        tiles_i, domain_i, tile_err = _build_locally_injective_patch_tiles(
            patch, idx, max_depth=max_depth, max_pairs=max_pairs
        )
        patch_tiles.append(tiles_i)
        patch_domains.append(domain_i)
        if tile_err:
            all_embedded = False
            reasons.append(f"patch {idx} embedding: {tile_err}")

    if not all_embedded or any(dom is None for dom in patch_domains):
        return False, self_intersection, reasons

    resolved_domains = tuple(dom for dom in patch_domains if dom is not None)
    for idx, tiles_i in enumerate(patch_tiles):
        ok, confirmed, reason = _certify_single_patch_tiles(
            patches,
            tiles_i,
            resolved_domains,
            scale,
            max_depth=max_depth,
            max_pairs=max_pairs,
        )
        if not ok:
            all_embedded = False
            self_intersection = self_intersection or confirmed
            reasons.append(f"patch {idx} embedding: {reason or 'not certified'}")

    topologies = _extract_face_boundary_topologies(model, resolved_domains)
    num_faces = len(patches)
    for i in range(num_faces):
        for j in range(i + 1, num_faces):
            ok, confirmed, msg = _certify_face_pair(
                i,
                j,
                patches,
                patch_tiles,
                topologies,
                aabbs,
                scale=scale,
                margin=margin,
                max_depth=max_depth,
                max_pairs=max_pairs,
            )
            if not ok:
                all_embedded = False
                self_intersection = self_intersection or confirmed
                reasons.append(msg)

    return all_embedded, self_intersection, reasons


def _validate_certification_inputs(
    volume_relative_tolerance: float,
    check_embedding: bool,
    embedding_max_depth: int,
    analysis_plan_id: str,
    /,
) -> tuple[float, bool, int, str]:
    tol = finite_real_scalar(volume_relative_tolerance, "volume_relative_tolerance")
    if tol <= 0.0:
        raise ValueError("volume_relative_tolerance must be finite and positive.")
    if not isinstance(check_embedding, bool):
        raise TypeError("check_embedding must be a bool.")
    depth = positive_integer(embedding_max_depth, "embedding_max_depth")
    plan_id = canonical_identifier(analysis_plan_id, "analysis_plan_id")
    return tol, check_embedding, depth, plan_id


def _certify_mass_properties(
    model: BRepModel, tol: float, /
) -> tuple[BRepMassProperties, bool, list[str], str]:
    mass_model = (
        assemble_brep_model(
            model.geometry,
            model.patches,
            model.parameter_bounds,
            model.orientation,
            model.physical_tags,
            coordinate_contract=model.coordinate_contract,
            source_id=model.source_id,
            source_format=model.report.source_format,
            source_digest=model.report.source_digest,
            import_policy_id=model.report.import_policy_id,
            converted_surface_count=model.report.converted_surface_count,
            curve_surface_tolerance=model.report.curve_surface_tolerance,
            curve_surface_scale=model.report.curve_surface_scale,
        )
        if any(trim is None for trim in model.trim_domains)
        else model
    )
    mass_properties = brep_mass_properties(mass_model, relative_tolerance=tol)
    reasons: list[str] = []
    if not mass_properties.status:
        return (
            mass_properties,
            False,
            ["mass properties reported no solids."],
            mass_model.model_id,
        )
    mass_certified = all(status == "certified" for status in mass_properties.status)
    if not mass_certified:
        for idx, (status, reason) in enumerate(
            zip(mass_properties.status, mass_properties.reasons, strict=True)
        ):
            if status != "certified":
                reasons.append(f"solid {idx} mass properties ({status}): {reason}")
    return mass_properties, mass_certified, reasons, mass_model.model_id


def _certify_nurbs_regularity_and_embedding(
    model: BRepModel,
    /,
    *,
    check_embedding: bool,
    max_depth: int,
) -> tuple[bool, float, bool, bool, list[str]]:
    bspline_patches: list[BSplineSurfacePatch] = []
    non_bspline: list[int] = []
    for idx, patch in enumerate(model.patches):
        if isinstance(patch, BSplineSurfacePatch):
            bspline_patches.append(patch)
        else:
            non_bspline.append(idx)

    if non_bspline:
        return (
            False,
            0.0,
            False,
            False,
            [
                f"CAD certification requires BSplineSurfacePatch faces; non-NURBS faces at {non_bspline}."
            ],
        )
    if not bspline_patches:
        return (
            False,
            0.0,
            False,
            False,
            ["CAD certification requires at least one BSplineSurfacePatch face."],
        )

    reasons: list[str] = []
    reg_bounds: list[float] = []
    regularity_certified = True
    for idx, patch in enumerate(bspline_patches):
        ok, jac_lb, reason = certify_surface_regularity(patch)
        reg_bounds.append(float(jac_lb))
        if not ok:
            regularity_certified = False
            reasons.append(f"patch {idx} regularity: {reason or 'not certified'}")
    min_certified_jacobian = min(reg_bounds)

    if check_embedding:
        embedding_certified, self_intersection_confirmed, emb_reasons = (
            _certify_model_embedding(model, tuple(bspline_patches), max_depth=max_depth)
        )
        reasons.extend(emb_reasons)
    else:
        embedding_certified = False
        self_intersection_confirmed = False
    return (
        regularity_certified,
        min_certified_jacobian,
        embedding_certified,
        self_intersection_confirmed,
        reasons,
    )


def _certification_diagnostics(
    *,
    mass_certified: bool,
    regularity_certified: bool,
    check_embedding: bool,
    embedding_certified: bool,
    self_intersection_confirmed: bool,
) -> tuple[str, ...]:
    diagnostics = [
        f"mass_properties:{'certified' if mass_certified else 'refused'}",
        f"regularity:{'certified' if regularity_certified else 'refused'}",
    ]
    if not check_embedding:
        diagnostics.append("embedding:skipped")
    elif self_intersection_confirmed:
        diagnostics.append("embedding:self_intersection")
    elif embedding_certified:
        diagnostics.append("embedding:certified")
    else:
        diagnostics.append("embedding:unverified")
    return tuple(diagnostics)


@checked
def certify_cad_design(
    model: BRepModel,
    /,
    *,
    volume_relative_tolerance: float = 1e-6,
    check_embedding: bool = True,
    embedding_max_depth: int = 7,
    analysis_plan_id: str = "cad-surrogate-design",
) -> CADDesignCertification:
    """Certify a final NURBS ``BRepModel`` for volume, continuous regularity, and embedding."""
    tol, check_emb, depth, plan_id = _validate_certification_inputs(
        volume_relative_tolerance,
        check_embedding,
        embedding_max_depth,
        analysis_plan_id,
    )
    mass_properties, mass_certified, mass_reasons, mass_model_id = (
        _certify_mass_properties(model, tol)
    )
    (
        regularity_certified,
        min_certified_jacobian,
        embedding_certified,
        self_intersection_confirmed,
        geom_reasons,
    ) = _certify_nurbs_regularity_and_embedding(
        model, check_embedding=check_emb, max_depth=depth
    )
    reasons = [*mass_reasons, *geom_reasons]

    accepted = (
        mass_certified
        and regularity_certified
        and (not check_emb or (embedding_certified and not self_intersection_confirmed))
    )
    execution_plan_id = canonical_fingerprint(
        {
            "kind": "cad-design-certification",
            "model_id": model.model_id,
            "mass_model_id": mass_model_id,
            "volume_relative_tolerance": tol,
            "check_embedding": check_emb,
            "embedding_max_depth": depth,
        }
    )
    diagnostics = _certification_diagnostics(
        mass_certified=mass_certified,
        regularity_certified=regularity_certified,
        check_embedding=check_emb,
        embedding_certified=embedding_certified,
        self_intersection_confirmed=self_intersection_confirmed,
    )
    qualification = DesignQualificationEvidence(
        tier=DerivativeTier.Q0,
        analysis_plan_id=plan_id,
        numeric_revision_id=model.source_revision or model.model_id,
        execution_plan_id=execution_plan_id,
        event_margins=(min_certified_jacobian,),
        event_ids=("min_certified_jacobian",),
        valid=accepted,
        diagnostic_ids=diagnostics,
    )
    return CADDesignCertification(
        mass_properties=mass_properties,
        regularity_certified=regularity_certified,
        min_certified_jacobian=min_certified_jacobian,
        embedding_certified=embedding_certified,
        self_intersection_confirmed=self_intersection_confirmed,
        qualification=qualification,
        accepted=accepted,
        reasons=tuple(reasons),
    )


__all__ = [
    "AnchoredCorrectionKind",
    "CADDesignCertification",
    "CADSurrogateDesignEvaluator",
    "CADSurrogateEvaluation",
    "certify_cad_design",
]
