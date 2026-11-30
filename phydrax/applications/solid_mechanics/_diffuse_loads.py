#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Local-normal conservative diffuse surface tractions for unfitted solid mechanics.

Projects a reference traction vector onto a diffuse zero-level-set interface
using pointwise nearest-patch normals queried from a ``TriangleBVH`` (3D) or
``SegmentBVH`` (2D). Pointwise normal alignment ``g_q = max(0, <n_sdf, n_local>)``
prevents traction spill onto opposite-facing walls inside thin features while
remaining exact on curved, cylindrical, and ring-shaped load patches.

Total force conservation is anchored ONCE at initial preparation by freezing
``conservation_scale = patch_area / W_discrete`` so that subsequent shape
updates do not spuriously renormalize the physical load magnitude.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import assert_never, final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float, real_number_array
from ...discretization._integration_domain import IntegrationDomain
from ...discretization.fem._unfitted import (
    DiffuseDomainPlan,
    DiffuseQuadratureFields,
    evaluate_diffuse_fields_at_points,
)
from ...equations._variational import coefficient, SourceAction
from ...geometry.simplicial._bvh import SegmentBVH, TriangleBVH
from ...integration._deformed_measure import DeformedMeasureState
from ...typing import checked
from ._loads import (
    _scalar_parameter,
    _single_evaluation,
    AbstractMechanicalLoad,
    MechanicalLoadEvaluation,
    MechanicalLoadSemantics,
    MechanicalLoadState,
)


type SurfacePatchBVH = TriangleBVH | SegmentBVH


def _patch_dimension(patch_bvh: SurfacePatchBVH, /) -> int:
    match patch_bvh:
        case SegmentBVH():
            return 2
        case TriangleBVH():
            return 3
        case _:
            assert_never(patch_bvh)


def _local_normal_alignment(
    patch_bvh: SurfacePatchBVH,
    points: Array,
    fields: DiffuseQuadratureFields,
    maximum_patch_distance: float,
    /,
) -> tuple[Array, Array, Array]:
    """Return ``(in_patch, raw_alignment, guarded_alignment)`` in pure JAX."""
    query = patch_bvh.query(points)
    max_dist = jnp.asarray(maximum_patch_distance, dtype=query.distance.dtype)
    in_patch = query.distance <= max_dist
    outward = fields.outward_normals.astype(query.normal.dtype)
    raw_alignment = ein.contract("...d,...d->...", outward, query.normal)
    zero = jnp.asarray(0.0, dtype=raw_alignment.dtype)
    alignment = jnp.where(
        in_patch & fields.normal_defined,
        jnp.maximum(raw_alignment, zero),
        zero,
    )
    return in_patch, raw_alignment, alignment


def _resolve_diffuse_fields_from_args(
    plan: DiffuseDomainPlan,
    args: object,
    /,
) -> DiffuseQuadratureFields:
    if isinstance(args, DiffuseQuadratureFields):
        return args
    if isinstance(args, Mapping) and "sdf_values" in args and "sdf_gradients" in args:
        return evaluate_diffuse_fields_at_points(
            plan, args["sdf_values"], args["sdf_gradients"]
        )
    if isinstance(args, tuple) and len(args) == 2:
        return evaluate_diffuse_fields_at_points(plan, args[0], args[1])
    raise ValueError(
        "DiffuseSurfaceTraction evaluation requires DiffuseQuadratureFields, "
        "a mapping with 'sdf_values'/'sdf_gradients', or a (sdf_values, sdf_gradients) "
        "tuple in args."
    )


def _extract_optional_diffuse_override(
    plan: DiffuseDomainPlan,
    args: object,
    /,
) -> DiffuseQuadratureFields | None:
    """Extract an explicit SDF override from runtime args, ignoring unrelated payloads."""
    payload = args
    if payload is None:
        return None
    if not isinstance(payload, (DiffuseQuadratureFields, Mapping)):
        from ...equations._finite_element_variational import (
            FiniteElementExecutionContext,
        )

        if isinstance(payload, FiniteElementExecutionContext):
            payload = payload.user_args
    if isinstance(payload, DiffuseQuadratureFields):
        return payload
    if (
        isinstance(payload, Mapping)
        and "sdf_values" in payload
        and "sdf_gradients" in payload
    ):
        return evaluate_diffuse_fields_at_points(
            plan, payload["sdf_values"], payload["sdf_gradients"]
        )
    return None


@final
class DiffuseLoadEvidence(StrictModule, NonTrainableState):
    """Initial-build conservation and local-normal spill-rejection evidence."""

    target_area: Array
    discrete_weight: Array
    conservation_scale: Array
    spill_rejected_fraction: Array
    minimum_normal_alignment: Array
    valid: Array
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        target_area: ArrayLike,
        discrete_weight: ArrayLike,
        conservation_scale: ArrayLike,
        spill_rejected_fraction: ArrayLike,
        minimum_normal_alignment: ArrayLike,
        valid: ArrayLike,
    ) -> None:
        area = real_number_array(target_area, "target_area")
        weight = real_number_array(discrete_weight, "discrete_weight")
        scale = real_number_array(conservation_scale, "conservation_scale")
        rejected = real_number_array(spill_rejected_fraction, "spill_rejected_fraction")
        min_align = real_number_array(
            minimum_normal_alignment, "minimum_normal_alignment"
        )
        raw_valid = np.asarray(valid)
        if raw_valid.dtype != np.bool_:
            raise TypeError("valid must be a boolean scalar.")
        valid_ = np.asarray(raw_valid, dtype=np.bool_)
        if any(
            arr.shape != () for arr in (area, weight, scale, rejected, min_align, valid_)
        ):
            raise ValueError("DiffuseLoadEvidence fields must be scalar values.")
        for name, arr in (
            ("target_area", area),
            ("discrete_weight", weight),
            ("conservation_scale", scale),
        ):
            if not np.isfinite(arr) or float(arr) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not np.isfinite(rejected) or not (0.0 <= float(rejected) <= 1.0):
            raise ValueError(
                "spill_rejected_fraction must be finite and lie in [0.0, 1.0]."
            )
        if not np.isfinite(min_align):
            raise ValueError("minimum_normal_alignment must be finite.")
        self.target_area = jnp.asarray(area, dtype=jnp.float64)
        self.discrete_weight = jnp.asarray(weight, dtype=jnp.float64)
        self.conservation_scale = jnp.asarray(scale, dtype=jnp.float64)
        self.spill_rejected_fraction = jnp.asarray(rejected, dtype=jnp.float64)
        self.minimum_normal_alignment = jnp.asarray(min_align, dtype=jnp.float64)
        self.valid = jnp.asarray(valid_, dtype=jnp.bool_)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "diffuse-load-evidence",
                "target_area": array_tree_fingerprint(area),
                "discrete_weight": array_tree_fingerprint(weight),
                "conservation_scale": array_tree_fingerprint(scale),
                "spill_rejected_fraction": array_tree_fingerprint(rejected),
                "minimum_normal_alignment": array_tree_fingerprint(min_align),
                "valid": array_tree_fingerprint(valid_),
            }
        )


@final
class DiffuseSurfaceTraction(AbstractMechanicalLoad):
    """Conservative diffuse body-form traction with local-normal spill rejection."""

    traction: Array
    patch_bvh: SurfacePatchBVH
    diffuse_plan: DiffuseDomainPlan
    conservation_scale: Array
    evidence: DiffuseLoadEvidence
    maximum_patch_distance: float = eqx.field(static=True)
    _load_id: str = eqx.field(static=True)
    _semantics: MechanicalLoadSemantics = eqx.field(static=True)

    @checked
    def __init__(
        self,
        traction: ArrayLike,
        patch_bvh: SurfacePatchBVH,
        diffuse_plan: DiffuseDomainPlan,
        conservation_scale: ArrayLike,
        evidence: DiffuseLoadEvidence,
        /,
        *,
        maximum_patch_distance: float,
        load_id: str,
    ) -> None:
        dim = _patch_dimension(patch_bvh)
        traction_host = real_number_array(traction, "traction")
        if traction_host.shape != (dim,) or not np.all(np.isfinite(traction_host)):
            raise ValueError(f"traction must be a finite vector of shape ({dim},).")
        scale_host = real_number_array(conservation_scale, "conservation_scale")
        if (
            scale_host.shape != ()
            or not np.isfinite(scale_host)
            or float(scale_host) <= 0.0
        ):
            raise ValueError("conservation_scale must be a finite positive scalar.")
        max_dist = positive_finite_float(maximum_patch_distance, "maximum_patch_distance")
        identifier = str(load_id)
        if not identifier:
            raise ValueError("load_id must be non-empty.")

        self.traction = jnp.asarray(traction_host, dtype=jnp.float64)
        self.patch_bvh = patch_bvh
        self.diffuse_plan = diffuse_plan
        self.conservation_scale = jnp.asarray(scale_host, dtype=jnp.float64)
        self.evidence = evidence
        self.maximum_patch_distance = max_dist
        self._load_id = identifier
        self._semantics = MechanicalLoadSemantics(
            "body",
            "reference",
            "reference",
            "reference",
            "potential",
            potential_certified=True,
            closure_id=None,
            orientation_id=None,
        )

    @property
    def load_id(self) -> str:
        return self._load_id

    @property
    def semantics(self) -> MechanicalLoadSemantics:
        return self._semantics

    @property
    def dimension(self) -> int:
        return _patch_dimension(self.patch_bvh)

    def _force_from_fields(
        self,
        points: Array,
        fields: DiffuseQuadratureFields,
        /,
        *,
        scale: ArrayLike = 1.0,
    ) -> Array:
        dim = self.dimension
        if points.ndim < 2 or points.shape[-1] != dim:
            raise ValueError(f"points must have trailing dimension {dim}.")
        if fields.sdf_values.shape != points.shape[:-1]:
            raise ValueError(
                "DiffuseQuadratureFields shape must match points leading axes."
            )
        _, _, alignment = _local_normal_alignment(
            self.patch_bvh, points, fields, self.maximum_patch_distance
        )
        scale_arr = jnp.asarray(scale, dtype=points.dtype)
        density = (
            self.conservation_scale.astype(points.dtype)
            * scale_arr
            * fields.dirac.astype(points.dtype)
            * alignment.astype(points.dtype)
        )
        return ein.contract("...,d->...d", density, self.traction.astype(points.dtype))

    def force_density(
        self,
        points: ArrayLike,
        sdf_values: ArrayLike,
        sdf_gradients: ArrayLike,
        /,
        *,
        scale: ArrayLike = 1.0,
    ) -> Array:
        """Evaluate local-normal guarded diffuse body force density in pure JAX."""
        pts = jnp.asarray(points, dtype=jnp.float64)
        fields = evaluate_diffuse_fields_at_points(
            self.diffuse_plan, sdf_values, sdf_gradients
        )
        return self._force_from_fields(pts, fields, scale=scale)

    def _evaluate(
        self,
        reference: Array,
        current: Array,
        measure: DeformedMeasureState,
        reference_normal: Array | None,
        current_normal: Array | None,
        state: MechanicalLoadState,
        args: object,
        /,
    ) -> MechanicalLoadEvaluation:
        del reference_normal, current_normal
        fields = _resolve_diffuse_fields_from_args(self.diffuse_plan, args)
        parameter = _scalar_parameter(state, current.dtype)
        force = self._force_from_fields(reference, fields, scale=parameter)
        potential = -ein.contract("...i,...i->...", force, current - reference)
        return _single_evaluation(force, potential, self, measure)


def _validate_diffuse_traction_inputs(
    dim: int,
    traction: ArrayLike,
    patch_area: float,
    quadrature_points: ArrayLike,
    quadrature_weights: ArrayLike,
    sdf_values: ArrayLike,
    sdf_gradients: ArrayLike,
    maximum_patch_distance: float,
    /,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    traction_host = real_number_array(traction, "traction")
    if traction_host.shape != (dim,) or not np.all(np.isfinite(traction_host)):
        raise ValueError(f"traction must be a finite vector of shape ({dim},).")
    area_val = positive_finite_float(patch_area, "patch_area")
    max_dist = positive_finite_float(maximum_patch_distance, "maximum_patch_distance")

    points_host = real_number_array(quadrature_points, "quadrature_points")
    if (
        points_host.ndim < 2
        or points_host.shape[-1] != dim
        or not np.all(np.isfinite(points_host))
    ):
        raise ValueError(
            f"quadrature_points must be finite with shape (..., {dim}) and rank >= 2."
        )
    leading = points_host.shape[:-1]
    weights_host = real_number_array(quadrature_weights, "quadrature_weights")
    if (
        weights_host.shape != leading
        or not np.all(np.isfinite(weights_host))
        or np.any(weights_host < 0.0)
    ):
        raise ValueError(
            f"quadrature_weights must be finite and non-negative with shape {leading}."
        )
    sdf_host = real_number_array(sdf_values, "sdf_values")
    grad_host = real_number_array(sdf_gradients, "sdf_gradients")
    if sdf_host.shape != leading or not np.all(np.isfinite(sdf_host)):
        raise ValueError(f"sdf_values must be finite with shape {leading}.")
    if grad_host.shape != (*leading, dim) or not np.all(np.isfinite(grad_host)):
        raise ValueError(f"sdf_gradients must be finite with shape {(*leading, dim)}.")
    return (
        traction_host,
        area_val,
        max_dist,
        points_host,
        weights_host,
        sdf_host,
        grad_host,
    )


@checked
def prepare_diffuse_surface_traction(
    traction: ArrayLike,
    patch_bvh: SurfacePatchBVH,
    patch_area: float,
    quadrature_points: ArrayLike,
    quadrature_weights: ArrayLike,
    sdf_values: ArrayLike,
    sdf_gradients: ArrayLike,
    diffuse_plan: DiffuseDomainPlan,
    /,
    *,
    maximum_patch_distance: float,
    load_id: str | None = None,
) -> DiffuseSurfaceTraction:
    """Prepare a diffuse surface traction with frozen initial-build conservation scale."""
    dim = _patch_dimension(patch_bvh)
    (
        traction_host,
        area_val,
        max_dist,
        points_host,
        weights_host,
        sdf_host,
        grad_host,
    ) = _validate_diffuse_traction_inputs(
        dim,
        traction,
        patch_area,
        quadrature_points,
        quadrature_weights,
        sdf_values,
        sdf_gradients,
        maximum_patch_distance,
    )

    points_jax = jnp.asarray(points_host, dtype=jnp.float64)
    weights_jax = jnp.asarray(weights_host, dtype=jnp.float64)
    fields = evaluate_diffuse_fields_at_points(diffuse_plan, sdf_host, grad_host)
    in_patch, raw_alignment, alignment = _local_normal_alignment(
        patch_bvh, points_jax, fields, max_dist
    )

    weighted_dirac = weights_jax * fields.dirac
    discrete_weight_val = float(np.asarray(jnp.sum(weighted_dirac * alignment)))
    if not math.isfinite(discrete_weight_val) or discrete_weight_val <= 0.0:
        raise ValueError(
            "Diffuse surface traction has non-positive discrete weight W_discrete <= 0; "
            "verify patch orientation, maximum_patch_distance, and SDF bandwidth."
        )
    zero = jnp.asarray(0.0, dtype=weighted_dirac.dtype)
    raw_patch_weight_val = float(
        np.asarray(jnp.sum(jnp.where(in_patch, weighted_dirac, zero)))
    )
    conservation_scale_val = area_val / discrete_weight_val
    tiny = float(np.finfo(np.float64).tiny)
    spill_rejected_val = float(
        np.clip(
            (raw_patch_weight_val - discrete_weight_val)
            / max(raw_patch_weight_val, tiny),
            0.0,
            1.0,
        )
    )
    accepted_mask = (
        np.asarray(in_patch, dtype=np.bool_)
        & np.asarray(fields.normal_defined, dtype=np.bool_)
        & (np.asarray(weighted_dirac, dtype=np.float64) > 0.0)
        & (np.asarray(raw_alignment, dtype=np.float64) > 0.0)
    )
    raw_align_host = np.asarray(raw_alignment, dtype=np.float64)
    min_alignment_val = float(np.min(raw_align_host[accepted_mask]))

    evidence = DiffuseLoadEvidence(
        target_area=area_val,
        discrete_weight=discrete_weight_val,
        conservation_scale=conservation_scale_val,
        spill_rejected_fraction=spill_rejected_val,
        minimum_normal_alignment=min_alignment_val,
        valid=True,
    )
    identifier = (
        canonical_fingerprint(
            {
                "kind": "diffuse-surface-traction",
                "traction": array_tree_fingerprint(traction_host),
                "diffuse_plan": diffuse_plan.plan_id,
                "maximum_patch_distance": max_dist,
                "evidence": evidence.evidence_id,
            }
        )
        if load_id is None
        else str(load_id)
    )
    if not identifier:
        raise ValueError("load_id must be non-empty.")
    return DiffuseSurfaceTraction(
        traction_host,
        patch_bvh,
        diffuse_plan,
        conservation_scale_val,
        evidence,
        maximum_patch_distance=max_dist,
        load_id=identifier,
    )


def _align_override_fields(
    fields: DiffuseQuadratureFields,
    expected_shape: tuple[int, ...],
    entity_indices: Array | None,
    max_entity_index: int,
    /,
) -> DiffuseQuadratureFields:
    """Match runtime override fields to exact evaluation shape or bound domain indices."""
    if fields.sdf_values.shape == expected_shape:
        return fields
    if (
        entity_indices is not None
        and fields.sdf_values.ndim == len(expected_shape)
        and fields.sdf_values.ndim >= 2
        and fields.sdf_values.shape[1:] == expected_shape[1:]
        and entity_indices.shape[0] == expected_shape[0]
        and fields.sdf_values.shape[0] > max_entity_index
    ):
        return DiffuseQuadratureFields(
            sdf_values=fields.sdf_values[entity_indices],
            sdf_gradients=fields.sdf_gradients[entity_indices],
            heaviside=fields.heaviside[entity_indices],
            dirac=fields.dirac[entity_indices],
            outward_normals=fields.outward_normals[entity_indices],
            normal_defined=fields.normal_defined[entity_indices],
        )
    raise ValueError(
        f"DiffuseQuadratureFields shape {fields.sdf_values.shape} does not match "
        f"evaluation shape {expected_shape}."
    )


def _slice_domain_sdf(
    sdf_host: np.ndarray,
    grad_host: np.ndarray,
    domain: IntegrationDomain | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Align full-mesh or pre-sliced quadrature SDF arrays to an optional cell domain."""
    if domain is None:
        return sdf_host, grad_host, None, -1
    if domain.kind != "cell":
        raise ValueError(
            "diffuse_surface_load_action requires a cell integration domain."
        )
    indices = np.asarray(domain.entity_indices, dtype=np.int32)
    if sdf_host.ndim < 2:
        raise ValueError("Subset domain SDF arrays must include a leading cell axis.")
    if indices.size == 0:
        return sdf_host[:0], grad_host[:0], indices, -1
    max_idx = int(np.max(indices))
    if sdf_host.shape[0] == indices.size:
        return sdf_host, grad_host, indices, max_idx
    if max_idx < sdf_host.shape[0]:
        return sdf_host[indices], grad_host[indices], indices, max_idx
    raise ValueError(
        f"sdf_values leading cell count {sdf_host.shape[0]} cannot cover domain "
        f"cell index {max_idx} and does not match domain size {indices.size}."
    )


@final
class _DiffuseSurfaceLoadEvaluator(StrictModule):
    """Callable PyTree evaluator keeping load and SDF arrays as dynamic leaves."""

    load: DiffuseSurfaceTraction
    sdf_values: Array
    sdf_gradients: Array
    entity_indices: Array | None = None
    max_entity_index: int = eqx.field(static=True, default=-1)

    def __call__(self, points: Array, args: object = None) -> Array:
        override = _extract_optional_diffuse_override(self.load.diffuse_plan, args)
        if override is not None:
            fields = _align_override_fields(
                override,
                points.shape[:-1],
                self.entity_indices,
                self.max_entity_index,
            )
            return self.load._force_from_fields(points, fields)
        return self.load.force_density(points, self.sdf_values, self.sdf_gradients)


@checked
def diffuse_surface_load_action(
    field_name: str,
    load: DiffuseSurfaceTraction,
    sdf_values: ArrayLike,
    sdf_gradients: ArrayLike,
    /,
    *,
    action_id: str = "diffuse-surface-load",
    domain: IntegrationDomain | None = None,
) -> SourceAction:
    """Wrap a prepared ``DiffuseSurfaceTraction`` as a variational ``SourceAction``."""
    field = str(field_name)
    identifier = str(action_id)
    if not field or not identifier:
        raise ValueError("field_name and action_id must be non-empty.")
    dim = load.dimension
    sdf_host = real_number_array(sdf_values, "sdf_values")
    grad_host = real_number_array(sdf_gradients, "sdf_gradients")
    if grad_host.shape != (*sdf_host.shape, dim):
        raise ValueError(
            f"sdf_gradients must have shape {(*sdf_host.shape, dim)}, "
            f"got {grad_host.shape}."
        )
    if not (np.all(np.isfinite(sdf_host)) and np.all(np.isfinite(grad_host))):
        raise ValueError("sdf_values and sdf_gradients must be finite.")
    bound_sdf, bound_grad, domain_indices, max_idx = _slice_domain_sdf(
        sdf_host, grad_host, domain
    )
    evaluator = _DiffuseSurfaceLoadEvaluator(
        load=load,
        sdf_values=jnp.asarray(bound_sdf, dtype=jnp.float64),
        sdf_gradients=jnp.asarray(bound_grad, dtype=jnp.float64),
        entity_indices=(
            None
            if domain_indices is None
            else jnp.asarray(domain_indices, dtype=jnp.int32)
        ),
        max_entity_index=max_idx,
    )
    coeff_payload: dict[str, object] = {
        "kind": "diffuse-surface-load-coefficient",
        "load_id": load.load_id,
        "action_id": identifier,
        "sdf_values": array_tree_fingerprint(bound_sdf),
        "sdf_gradients": array_tree_fingerprint(bound_grad),
    }
    if domain is not None:
        coeff_payload["domain_id"] = domain.domain_id
    coeff_id = canonical_fingerprint(coeff_payload)
    source = coefficient(evaluator, coefficient_id=coeff_id, location="point")
    return SourceAction(field, source, action_id=identifier, domain=domain)


__all__ = [
    "DiffuseLoadEvidence",
    "DiffuseSurfaceTraction",
    "SurfacePatchBVH",
    "diffuse_surface_load_action",
    "prepare_diffuse_surface_traction",
]
