#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""H1 Exterior Nitsche and Ghost-Penalty Facet Actions for 2D/3D Finite Elements.

Provides:

- ``ExteriorNitscheAction``: consistent weak Dirichlet / sliding / oblique-roller
  imposition for scalar and vector H1 finite-element fields across three mutually
  exclusive geometric modes:
  1. Body-fitted exterior facets (2D/3D triangles, quadrilaterals, tetrahedra,
     hexahedra).
  2. Sharp CutFEM embedded interfaces via ``EmbeddedSurfaceQuadrature``.
  3. Diffuse-domain boundary bands via ``DiffuseDomainPlan`` and a nodal SDF.
- ``GhostPenaltyFacetAction``: interior-facet normal-gradient jump stabilization
  for scalar and vector H1 CutFEM fields on 2D/3D meshes.

Gradient convention passed to ``flux_evaluator(values, gradients, points, normals, context)``:
- Scalar fields (``component_shape == ()``): ``values`` has shape ``(...,)`` and
  ``gradients`` has shape ``(..., dim)`` with ``gradients[..., r] = d u / d x_r``.
- Vector fields (``component_shape == (comp,)``): ``values`` has shape
  ``(..., comp)`` and ``gradients`` has shape ``(..., dim, comp)`` with
  ``gradients[..., r, c] = d u_c / d x_r`` (``(..., coord, comp)`` order, matching
  ``CellResidualAction`` and ``LinearElasticityKernel``). For finite-strain
  constitutive laws expecting ``F = I + (comp, coord)``, transpose the last two
  axes via ``jnp.swapaxes(gradients, -1, -2)``.
"""

from __future__ import annotations

from collections.abc import Callable
from math import prod
from typing import assert_never, final, Literal, NamedTuple, TYPE_CHECKING

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization._cell_geometry import (
    PerCellRestrictedCellGeometryElement,
    ScalarCoordinateElement,
)
from ...discretization._cell_geometry_validity import cell_jacobian_inverse_and_measure
from ...discretization._cell_mesh import CellBlock
from ...discretization._integration_domain import IntegrationDomain
from ...discretization._reference_cell import reference_cell_topology
from ...discretization.fem._embedded import EmbeddedSurfaceQuadrature
from ...discretization.fem._generic import (
    FiniteElementDiscretization,
    FiniteElementRuntimeData,
)
from ...discretization.fem._reference_operator import (
    _facet_corner_parameters,
    _reference_facet_shape,
    reference_facet_embedding,
)
from ...discretization.fem._unfitted import (
    DiffuseDomainPlan,
    evaluate_diffuse_fields,
)
from ...linalg import OperatorProperties
from ...sparse import (
    EdgeRelation,
    RelationAccumulation,
    scatter_local as _scatter_local,
    SparseCoordinateOperator,
)
from ...typing import checked, parse
from .._variational import (
    _CoefficientInput,
    _IntegrationRules,
    _normalize_rules,
    coefficient,
    IntegrationRule as ReferenceRule,
    VariationalActionDescriptor,
    VariationalCoefficient,
)
from ._operators import FiniteElementFacetMetricData, FiniteElementMetricData


if TYPE_CHECKING:
    from .._finite_element_variational import FiniteElementExecutionContext
    from ._worksets import CompiledWorkset


type ExteriorNitscheVariant = Literal["symmetric", "incomplete", "nonsymmetric"]
type NitscheSymmetryTangentMode = Literal["exact", "stop_gradient"]
type NitscheProjectorMode = Literal["full", "normal", "tangential"]
type NitscheGeometryMode = Literal[
    "exterior_facet",
    "embedded_surface",
    "diffuse_domain",
]


def _theta_for_variant(variant: ExteriorNitscheVariant, /) -> float:
    match variant:
        case "symmetric":
            return 1.0
        case "incomplete":
            return 0.0
        case "nonsymmetric":
            return -1.0
        case _:
            assert_never(variant)


def _use_stop_gradient(mode: NitscheSymmetryTangentMode, /) -> bool:
    match mode:
        case "exact":
            return False
        case "stop_gradient":
            return True
        case _:
            assert_never(mode)


@final
class NitscheNormalProjector(StrictModule, NonTrainableState):
    """Normal-dependent symmetric projector ``P_D(n)`` for vector Nitsche boundaries."""

    mode: NitscheProjectorMode = eqx.field(static=True)
    projector_id: str = eqx.field(static=True)

    def __init__(self, mode: NitscheProjectorMode = "full", /) -> None:
        parsed = parse(mode, NitscheProjectorMode, "mode")
        self.mode = parsed
        self.projector_id = canonical_fingerprint(
            {
                "kind": "nitsche-normal-projector",
                "mode": parsed,
            }
        )

    def evaluate(self, normals: Array, /) -> Array:
        """Evaluate ``(..., dim, dim)`` symmetric projector from unit outward normals."""
        dim = normals.shape[-1]
        match self.mode:
            case "full":
                eye = jnp.eye(dim, dtype=normals.dtype)
                return jnp.broadcast_to(eye, normals.shape[:-1] + (dim, dim))
            case "normal":
                return normals[..., :, None] * normals[..., None, :]
            case "tangential":
                eye = jnp.broadcast_to(
                    jnp.eye(dim, dtype=normals.dtype),
                    normals.shape[:-1] + (dim, dim),
                )
                return eye - normals[..., :, None] * normals[..., None, :]
            case _:
                assert_never(self.mode)


def normal_projector(mode: NitscheProjectorMode = "full", /) -> NitscheNormalProjector:
    """Build a normal-dependent Nitsche projector (``full``, ``normal``, or ``tangential``)."""
    return NitscheNormalProjector(mode)


@final
class _DiffusionNitscheFlux(StrictModule, NonTrainableState):
    """Conormal diffusive flux ``t(u) = (k grad u) . n`` for scalar or vector fields."""

    diffusivity: Array

    def __init__(self, diffusivity: ArrayLike = 1.0, /) -> None:
        kappa = jnp.asarray(diffusivity, dtype=jnp.float64)
        if kappa.ndim not in (0, 2) or (
            kappa.ndim == 2 and kappa.shape[0] != kappa.shape[1]
        ):
            raise ValueError(
                "Nitsche diffusivity must be a scalar or square (d, d) matrix."
            )
        self.diffusivity = kappa

    def __call__(
        self,
        values: Array,
        gradients: Array,
        points: Array,
        normals: Array,
        context: object,
        /,
    ) -> Array:
        del context
        kappa = self.diffusivity.astype(gradients.dtype)
        is_scalar = values.ndim == points.ndim - 1
        if kappa.ndim == 0:
            if is_scalar:
                return kappa * jnp.sum(gradients * normals, axis=-1)
            return kappa * ein.contract("...dc,...d->...c", gradients, normals)
        if is_scalar:
            return ein.contract("...d,de,...e->...", normals, kappa, gradients)
        return ein.contract("...d,de,...ec->...c", normals, kappa, gradients)


def diffusion_nitsche_flux(diffusivity: ArrayLike = 1.0, /) -> _DiffusionNitscheFlux:
    """Return a Nitsche flux evaluator ``t(u) = (k grad u) . n`` for diffusion."""
    return _DiffusionNitscheFlux(diffusivity)


@final
class _LinearElasticityNitscheFlux(StrictModule, NonTrainableState):
    """Cauchy traction ``t(u) = sigma(u) n`` for isotropic linear elasticity."""

    lame_lambda: Array
    shear_modulus: Array

    def __init__(self, lame_lambda: ArrayLike, shear_modulus: ArrayLike, /) -> None:
        lam = jnp.asarray(lame_lambda, dtype=jnp.float64)
        mu = jnp.asarray(shear_modulus, dtype=jnp.float64)
        if lam.shape != () or mu.shape != ():
            raise ValueError("Linear elasticity Lame moduli must be scalar.")
        self.lame_lambda = lam
        self.shear_modulus = mu

    def __call__(
        self,
        values: Array,
        gradients: Array,
        points: Array,
        normals: Array,
        context: object,
        /,
    ) -> Array:
        del values, points, context
        if gradients.ndim < 2 or gradients.shape[-1] != gradients.shape[-2]:
            raise ValueError("Linear elasticity Nitsche flux requires square gradients.")
        dim = gradients.shape[-1]
        strain = 0.5 * (gradients + jnp.swapaxes(gradients, -1, -2))
        trace = jnp.trace(strain, axis1=-2, axis2=-1)
        eye = jnp.broadcast_to(jnp.eye(dim, dtype=strain.dtype), strain.shape)
        lam = self.lame_lambda.astype(strain.dtype)
        mu = self.shear_modulus.astype(strain.dtype)
        stress = lam * trace[..., None, None] * eye + 2.0 * mu * strain
        return ein.contract("...ac,...c->...a", stress, normals)


def linear_elasticity_nitsche_flux(
    lame_lambda: ArrayLike,
    shear_modulus: ArrayLike,
    /,
) -> _LinearElasticityNitscheFlux:
    """Return a Nitsche traction evaluator ``t(u) = sigma(u) n`` for Hookean elasticity."""
    return _LinearElasticityNitscheFlux(lame_lambda, shear_modulus)


type _NitscheProjectorInput = (
    VariationalCoefficient | NitscheNormalProjector | ArrayLike | None
)


def _validate_embedded_surface_mode(
    domain: IntegrationDomain | None,
    surface_quadrature: EmbeddedSurfaceQuadrature,
    diffuse_sdf: ArrayLike | None,
    rules: tuple[tuple[str, ReferenceRule], ...],
    /,
) -> None:
    if not isinstance(surface_quadrature, EmbeddedSurfaceQuadrature):
        raise TypeError("surface_quadrature must be EmbeddedSurfaceQuadrature or None.")
    if diffuse_sdf is not None:
        raise ValueError(
            "diffuse_sdf cannot be supplied when surface_quadrature is active."
        )
    if domain is not None and (
        not isinstance(domain, IntegrationDomain)
        or domain.kind != "cell"
        or domain.support_id != surface_quadrature.domain.support_id
    ):
        raise ValueError(
            "Embedded surface Nitsche domain must be a compatible cell domain."
        )
    if rules:
        raise ValueError(
            "Embedded surface Nitsche does not accept reference quadrature rules."
        )


def _validate_diffuse_domain_mode(
    domain: IntegrationDomain | None,
    diffuse_plan: DiffuseDomainPlan,
    diffuse_sdf: ArrayLike | None,
    /,
) -> Array:
    if not isinstance(diffuse_plan, DiffuseDomainPlan):
        raise TypeError("diffuse_plan must be DiffuseDomainPlan or None.")
    if diffuse_sdf is None:
        raise ValueError("Diffuse-domain Nitsche requires diffuse_sdf.")
    sdf = jnp.asarray(diffuse_sdf, dtype=jnp.float64)
    if sdf.ndim != 1 or sdf.shape[0] == 0:
        raise ValueError("diffuse_sdf must be a non-empty rank-1 nodal array.")
    if domain is not None and (
        not isinstance(domain, IntegrationDomain) or domain.kind != "cell"
    ):
        raise ValueError("Diffuse-domain Nitsche requires a cell domain.")
    return sdf


def _validate_nitsche_geometry_mode(
    domain: IntegrationDomain | None,
    surface_quadrature: EmbeddedSurfaceQuadrature | None,
    diffuse_plan: DiffuseDomainPlan | None,
    diffuse_sdf: ArrayLike | None,
    rules: tuple[tuple[str, ReferenceRule], ...],
    /,
) -> Array | None:
    if surface_quadrature is not None and diffuse_plan is not None:
        raise ValueError(
            "ExteriorNitscheAction cannot combine surface_quadrature and diffuse_plan."
        )
    if surface_quadrature is not None:
        _validate_embedded_surface_mode(domain, surface_quadrature, diffuse_sdf, rules)
        return None
    if diffuse_plan is not None:
        return _validate_diffuse_domain_mode(domain, diffuse_plan, diffuse_sdf)
    if diffuse_sdf is not None:
        raise ValueError("diffuse_sdf requires diffuse_plan.")
    if domain is not None and (
        not isinstance(domain, IntegrationDomain) or domain.kind != "exterior_facet"
    ):
        raise ValueError(
            "Body-fitted ExteriorNitscheAction requires an exterior_facet domain."
        )
    return None


def _coerce_nitsche_projector(
    projector: _NitscheProjectorInput, /
) -> VariationalCoefficient | NitscheNormalProjector | None:
    if projector is None or isinstance(
        projector, (VariationalCoefficient, NitscheNormalProjector)
    ):
        return projector
    return coefficient(projector)


@final
class ExteriorNitscheAction(StrictModule, NonTrainableState):
    """Consistent H1 Nitsche boundary imposition across body-fitted, cut, and diffuse modes."""

    field_name: str = eqx.field(static=True)
    target_value: VariationalCoefficient
    flux_evaluator: Callable[..., ArrayLike]
    flux_id: str = eqx.field(static=True)
    projector: VariationalCoefficient | NitscheNormalProjector | None
    penalty: VariationalCoefficient
    variant: ExteriorNitscheVariant = eqx.field(static=True)
    symmetry_tangent: NitscheSymmetryTangentMode = eqx.field(static=True)
    domain: IntegrationDomain | None
    surface_quadrature: EmbeddedSurfaceQuadrature | None
    diffuse_plan: DiffuseDomainPlan | None
    diffuse_sdf: Array | None
    support_weight: VariationalCoefficient | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        field_name: str,
        target_value: _CoefficientInput,
        flux_evaluator: Callable[..., ArrayLike],
        penalty: _CoefficientInput,
        /,
        *,
        flux_id: str,
        projector: _NitscheProjectorInput = None,
        variant: ExteriorNitscheVariant = "symmetric",
        symmetry_tangent: NitscheSymmetryTangentMode = "exact",
        domain: IntegrationDomain | None = None,
        surface_quadrature: EmbeddedSurfaceQuadrature | None = None,
        diffuse_plan: DiffuseDomainPlan | None = None,
        diffuse_sdf: ArrayLike | None = None,
        support_weight: _CoefficientInput | None = None,
        rules: _IntegrationRules = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        flux_identifier = str(flux_id)
        identifier = str(action_id)
        if not field or not flux_identifier or not identifier:
            raise ValueError(
                "ExteriorNitscheAction field_name, flux_id, and action_id must be non-empty."
            )
        if not callable(flux_evaluator):
            raise TypeError("flux_evaluator must be callable.")
        variant_ = parse(variant, ExteriorNitscheVariant, "variant")
        sym_mode = parse(symmetry_tangent, NitscheSymmetryTangentMode, "symmetry_tangent")
        normalized_rules = _normalize_rules(rules)
        sdf = _validate_nitsche_geometry_mode(
            domain,
            surface_quadrature,
            diffuse_plan,
            diffuse_sdf,
            normalized_rules,
        )
        self.field_name = field
        self.target_value = (
            target_value
            if isinstance(target_value, VariationalCoefficient)
            else coefficient(target_value)
        )
        self.flux_evaluator = flux_evaluator
        self.flux_id = flux_identifier
        self.projector = _coerce_nitsche_projector(projector)
        self.penalty = (
            penalty
            if isinstance(penalty, VariationalCoefficient)
            else coefficient(penalty)
        )
        self.variant = variant_
        self.symmetry_tangent = sym_mode
        self.domain = domain
        self.surface_quadrature = surface_quadrature
        self.diffuse_plan = diffuse_plan
        self.diffuse_sdf = sdf
        self.support_weight = (
            None
            if support_weight is None
            else (
                support_weight
                if isinstance(support_weight, VariationalCoefficient)
                else coefficient(support_weight)
            )
        )
        self.rules = normalized_rules
        self.action_id = identifier

    @property
    def geometry_mode(self) -> NitscheGeometryMode:
        if self.surface_quadrature is not None:
            return "embedded_surface"
        if self.diffuse_plan is not None:
            return "diffuse_domain"
        return "exterior_facet"

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        coefficients = [self.target_value, self.penalty]
        if isinstance(self.projector, VariationalCoefficient):
            coefficients.append(self.projector)
        if self.support_weight is not None:
            coefficients.append(self.support_weight)
        default_domain = (
            "exterior_facet" if self.geometry_mode == "exterior_facet" else "cell"
        )
        return VariationalActionDescriptor(
            "residual",
            default_domain,
            (self.field_name,),
            (self.field_name,),
            (
                (self.field_name, "value"),
                (self.field_name, "grad"),
                (self.field_name, "normal-trace"),
            ),
            provider_action_kind="exterior-nitsche",
            coefficient_values=tuple(coefficients),
            evaluator=self.flux_evaluator,
            provider_offers=("native",),
        )


@final
class GhostPenaltyFacetAction(StrictModule, NonTrainableState):
    """Interior-facet normal-gradient jump stabilization for unfitted H1 CutFEM."""

    field_name: str = eqx.field(static=True)
    penalty: VariationalCoefficient
    order: int = eqx.field(static=True)
    domain: IntegrationDomain
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        field_name: str,
        penalty: _CoefficientInput,
        domain: IntegrationDomain,
        /,
        *,
        order: int = 1,
        rules: _IntegrationRules = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not identifier:
            raise ValueError(
                "GhostPenaltyFacetAction field_name and action_id must be non-empty."
            )
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError("GhostPenaltyFacetAction order must be an integer >= 1.")
        if domain.kind != "interior_facet":
            raise ValueError(
                "GhostPenaltyFacetAction requires an interior_facet IntegrationDomain."
            )
        penalty_ = (
            penalty
            if isinstance(penalty, VariationalCoefficient)
            else coefficient(penalty)
        )
        if penalty_.evaluator is None:
            if jnp.iscomplexobj(penalty_.value):
                raise TypeError("GhostPenaltyFacetAction penalty must be real.")
            if not isinstance(penalty_.value, jax_core.Tracer) and (
                not bool(jnp.all(jnp.isfinite(penalty_.value)))
                or bool(jnp.any(penalty_.value < 0.0))
            ):
                raise ValueError(
                    "GhostPenaltyFacetAction penalty must be finite and non-negative."
                )
        self.field_name = field
        self.penalty = penalty_
        self.order = order
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "residual",
            "interior_facet",
            (self.field_name,),
            (self.field_name,),
            ((self.field_name, "grad"), (self.field_name, "jump")),
            provider_action_kind="ghost-penalty-facet",
            coefficient_values=(self.penalty,),
            provider_offers=("native",),
        )


def _runtime_coordinates(context: FiniteElementExecutionContext, /) -> Array:
    if not isinstance(context.runtime, FiniteElementRuntimeData):
        raise TypeError(
            "Finite-element Nitsche/ghost execution requires FiniteElementRuntimeData."
        )
    return context.runtime.coordinates


def _block_cell_offset(
    discretization: FiniteElementDiscretization, block_index: int, /
) -> int:
    return sum(block.cell_count for block in discretization.mesh.blocks[:block_index])


def _apply_cell_transform_forward(transform: Array, values: Array, /) -> Array:
    return ein.contract("cab,cb...->ca...", transform, values)


def _apply_cell_transform_transpose(transform: Array, values: Array, /) -> Array:
    return ein.contract("cai,ca...->ci...", transform, values)


def _evaluate_coefficient_batch(
    coeff: VariationalCoefficient,
    points: Array,
    context: FiniteElementExecutionContext,
    /,
    *,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
    side: str,
    value_shape: tuple[int, ...],
) -> Array:
    values = coeff.evaluate(
        points,
        context,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
        side=side if coeff.side != "none" else None,
    )
    point_shape = points.shape[:-1]
    expected = point_shape + value_shape
    if values.shape == ():
        return jnp.broadcast_to(values, expected)
    if values.shape == point_shape and value_shape:
        return jnp.broadcast_to(
            values.reshape(point_shape + (1,) * len(value_shape)),
            expected,
        )
    if values.shape != expected:
        raise ValueError(
            f"Nitsche coefficient must evaluate to {expected}; got {values.shape}."
        )
    return values


def _evaluate_nitsche_tensor_coefficient_batch(
    coeff: VariationalCoefficient,
    points: Array,
    context: FiniteElementExecutionContext,
    /,
    *,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
    side: str,
    comp_dim: int,
    label: str,
) -> tuple[Array, bool]:
    """Evaluate a scalar-or-(d, d) Nitsche coefficient without shape collision.

    Returns ``(values, is_scalar)`` with shape ``point_shape`` when scalar or
    ``point_shape + (comp_dim, comp_dim)`` when matrix-valued. Callable
    coefficients are evaluated on flattened ``(N, dim)`` coordinates so scalar
    constants ``()``, scalar fields ``(N,)``, matrix constants ``(d, d)``, and
    matrix fields ``(N, d, d)`` have strictly distinct ranks (0, 1, 2, 3).
    """
    point_shape = points.shape[:-1]
    observed_side = side if coeff.side != "none" else None
    if coeff.evaluator is None:
        values = coeff.evaluate(
            points,
            context,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            side=observed_side,
        )
        if values.shape == point_shape:
            return values, True
        if values.shape == point_shape + (comp_dim, comp_dim):
            return values, False
        raise ValueError(
            f"{label} must have shape {point_shape} or "
            f"{point_shape + (comp_dim, comp_dim)}; got {values.shape}."
        )
    flat_points = points.reshape((-1, points.shape[-1]))
    n_points = flat_points.shape[0]
    values = coeff.evaluate(
        flat_points,
        context,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
        side=observed_side,
    )
    if values.shape == ():
        return jnp.broadcast_to(values, point_shape), True
    if values.shape == (n_points,):
        return values.reshape(point_shape), True
    if values.shape == (comp_dim, comp_dim):
        return jnp.broadcast_to(values, point_shape + (comp_dim, comp_dim)), False
    if values.shape == (n_points, comp_dim, comp_dim):
        return values.reshape(point_shape + (comp_dim, comp_dim)), False
    raise ValueError(
        f"{label} must be scalar or ({comp_dim}, {comp_dim}); got {values.shape}."
    )


def _evaluate_nitsche_projector_batch(
    action: ExteriorNitscheAction,
    points: Array,
    normals: Array,
    context: FiniteElementExecutionContext,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
    side: str,
    component_shape: tuple[int, ...],
    /,
) -> Array | None:
    proj = action.projector
    if proj is None:
        return None
    if not component_shape:
        if isinstance(proj, NitscheNormalProjector):
            if proj.mode == "full":
                return None
            raise ValueError(
                f"Nitsche projector mode {proj.mode!r} requires a vector field."
            )
        return _evaluate_coefficient_batch(
            proj,
            points,
            context,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            side=side,
            value_shape=(),
        )
    if len(component_shape) != 1:
        raise ValueError("ExteriorNitscheAction supports scalar or rank-1 vector fields.")
    comp_dim = component_shape[0]
    if isinstance(proj, NitscheNormalProjector):
        if normals.shape[-1] != comp_dim:
            raise ValueError(
                "Normal projector requires vector component dimension equal to spatial dimension."
            )
        return proj.evaluate(normals)
    evaluated, is_scalar = _evaluate_nitsche_tensor_coefficient_batch(
        proj,
        points,
        context,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
        side=side,
        comp_dim=comp_dim,
        label="Vector Nitsche projector",
    )
    if is_scalar:
        eye = jnp.broadcast_to(
            jnp.eye(comp_dim, dtype=evaluated.dtype),
            evaluated.shape + (comp_dim, comp_dim),
        )
        return evaluated[..., None, None] * eye
    return evaluated


def _evaluate_nitsche_penalty_batch(
    action: ExteriorNitscheAction,
    points: Array,
    context: FiniteElementExecutionContext,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
    side: str,
    component_shape: tuple[int, ...],
    /,
) -> Array:
    if not component_shape:
        return _evaluate_coefficient_batch(
            action.penalty,
            points,
            context,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            side=side,
            value_shape=(),
        )
    comp_dim = component_shape[0]
    evaluated, _ = _evaluate_nitsche_tensor_coefficient_batch(
        action.penalty,
        points,
        context,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
        side=side,
        comp_dim=comp_dim,
        label="Vector Nitsche penalty",
    )
    return evaluated


def _nitsche_entity_residual(
    u_ref: Array,
    basis: Array,
    phys_grad: Array,
    points: Array,
    eff_weights: Array,
    normals: Array,
    u_target: Array,
    penalty: Array,
    projector: Array | None,
    action: ExteriorNitscheAction,
    context: FiniteElementExecutionContext,
    /,
) -> Array:
    """Single-entity Nitsche weak residual in pre-``cell_transforms`` basis coordinates."""
    theta = _theta_for_variant(action.variant)
    stop_grad = _use_stop_gradient(action.symmetry_tangent)
    is_scalar = u_ref.ndim == 1
    if is_scalar:
        u_val = ein.contract("qi,i->q", basis, u_ref)
        u_grad = ein.contract("qid,i->qd", phys_grad, u_ref)
        diff = u_val - u_target
        proj_diff = diff if projector is None else projector * diff
        traction = jnp.asarray(
            action.flux_evaluator(u_val, u_grad, points, normals, context),
            dtype=u_ref.dtype,
        )
        raw_val = -traction + penalty * proj_diff
        val_term = raw_val if projector is None else projector * raw_val
        residual = ein.contract("q,qi,q->i", eff_weights, basis, val_term)
        if theta != 0.0:
            v_lin = jax.lax.stop_gradient(u_val) if stop_grad else u_val
            g_lin = jax.lax.stop_gradient(u_grad) if stop_grad else u_grad
            _, vjp_fn = jax.vjp(
                lambda v_a, g_a: jnp.asarray(
                    action.flux_evaluator(v_a, g_a, points, normals, context),
                    dtype=u_ref.dtype,
                ),
                v_lin,
                g_lin,
            )
            g_val, g_grad = vjp_fn(eff_weights * proj_diff)
            sym = ein.contract("qi,q->i", basis, g_val) + ein.contract(
                "qid,qd->i", phys_grad, g_grad
            )
            residual = residual - theta * sym
        return residual

    u_val = ein.contract("qi,ic->qc", basis, u_ref)
    u_grad = ein.contract("qid,ic->qdc", phys_grad, u_ref)
    diff = u_val - u_target
    proj_diff = diff if projector is None else ein.contract("qab,qb->qa", projector, diff)
    traction = jnp.asarray(
        action.flux_evaluator(u_val, u_grad, points, normals, context),
        dtype=u_ref.dtype,
    )
    gamma_diff = (
        penalty[:, None] * proj_diff
        if penalty.ndim == 1
        else ein.contract("qab,qb->qa", penalty, proj_diff)
    )
    raw_val = -traction + gamma_diff
    val_term = (
        raw_val if projector is None else ein.contract("qba,qb->qa", projector, raw_val)
    )
    residual = ein.contract("q,qi,qc->ic", eff_weights, basis, val_term)
    if theta != 0.0:
        v_lin = jax.lax.stop_gradient(u_val) if stop_grad else u_val
        g_lin = jax.lax.stop_gradient(u_grad) if stop_grad else u_grad
        _, vjp_fn = jax.vjp(
            lambda v_a, g_a: jnp.asarray(
                action.flux_evaluator(v_a, g_a, points, normals, context),
                dtype=u_ref.dtype,
            ),
            v_lin,
            g_lin,
        )
        g_val, g_grad = vjp_fn(eff_weights[:, None] * proj_diff)
        sym = ein.contract("qi,qc->ic", basis, g_val) + ein.contract(
            "qid,qdc->ic", phys_grad, g_grad
        )
        residual = residual - theta * sym
    return residual


def _batched_nitsche_local_and_tangent(
    u_ref: Array,
    basis: Array,
    phys_grad: Array,
    points: Array,
    eff_weights: Array,
    normals: Array,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
    side: str,
    action: ExteriorNitscheAction,
    context: FiniteElementExecutionContext,
    /,
    *,
    compute_tangent: bool,
) -> Array:
    component_shape = u_ref.shape[2:]
    u_target = _evaluate_coefficient_batch(
        action.target_value,
        points,
        context,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
        side=side,
        value_shape=component_shape,
    )
    penalty = _evaluate_nitsche_penalty_batch(
        action,
        points,
        context,
        entity_indices,
        support_id,
        entity_set_id,
        rule_id,
        side,
        component_shape,
    )
    projector = _evaluate_nitsche_projector_batch(
        action,
        points,
        normals,
        context,
        entity_indices,
        support_id,
        entity_set_id,
        rule_id,
        side,
        component_shape,
    )
    if action.support_weight is not None:
        weight_factor = _evaluate_coefficient_batch(
            action.support_weight,
            points,
            context,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            side=side,
            value_shape=(),
        )
        eff_weights = eff_weights * weight_factor
    basis_batched = (
        jnp.broadcast_to(basis[None, :, :], (u_ref.shape[0],) + basis.shape)
        if basis.ndim == 2
        else basis
    )
    proj_axis = None if projector is None else 0

    def single(
        u_i: Array,
        b_i: Array,
        g_i: Array,
        p_i: Array,
        w_i: Array,
        n_i: Array,
        t_i: Array,
        pen_i: Array,
        pr_i: Array | None,
    ) -> Array:
        return _nitsche_entity_residual(
            u_i, b_i, g_i, p_i, w_i, n_i, t_i, pen_i, pr_i, action, context
        )

    fn = jax.jacfwd(single, argnums=0) if compute_tangent else single
    return jax.vmap(
        fn,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, proj_axis),
    )(
        u_ref,
        basis_batched,
        phys_grad,
        points,
        eff_weights,
        normals,
        u_target,
        penalty,
        projector,
    )


def _apply_coordinate_measure(
    discretization: FiniteElementDiscretization,
    points: Array,
    weights: Array,
    coordinates: Array,
    /,
) -> Array:
    measure = discretization.coordinate_measure
    if measure is None:
        return weights
    weighted = measure.weight(points, weights, frame=measure.frame)
    if measure.radial_axis is not None:
        valid = jnp.all(jnp.isfinite(coordinates)) & jnp.all(
            coordinates[..., measure.radial_axis] >= 0.0
        )
        weighted = jnp.where(valid, weighted, jnp.nan)
    return weighted


def _evaluate_embedded_surface_geometry(
    discretization: FiniteElementDiscretization,
    field_index: int,
    block_index: int,
    local_cells: Array,
    owner_cells: Array,
    workset_valid: Array,
    surface_quadrature: EmbeddedSurfaceQuadrature,
    coordinates: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    sq_entities = jnp.asarray(surface_quadrature.domain.entity_indices, dtype=jnp.int32)
    order = jnp.argsort(sq_entities)
    sorted_entities = sq_entities[order]
    pos = jnp.searchsorted(sorted_entities, owner_cells)
    safe_pos = jnp.clip(pos, 0, sorted_entities.shape[0] - 1)
    matched = sorted_entities[safe_pos] == owner_cells
    rows = order[safe_pos]

    ref_pts = surface_quadrature.reference_points[rows].astype(coordinates.dtype)
    valid = surface_quadrature.valid[rows] & matched[:, None] & workset_valid[:, None]
    phys_weights = jnp.where(
        valid,
        surface_quadrature.physical_weights[rows].astype(coordinates.dtype),
        jnp.asarray(0.0, dtype=coordinates.dtype),
    )
    dim = ref_pts.shape[2]
    unit_fallback = jnp.broadcast_to(
        jnp.zeros((dim,), dtype=coordinates.dtype).at[0].set(1.0),
        ref_pts.shape,
    )
    normals = jnp.where(
        valid[..., None],
        surface_quadrature.outward_normals[rows].astype(coordinates.dtype),
        unit_fallback,
    )
    count, q_cap, _ = ref_pts.shape
    flat_pts = ref_pts.reshape((count * q_cap, dim))

    coord_element = discretization.coordinate_elements[block_index]
    if isinstance(coord_element, PerCellRestrictedCellGeometryElement) or not isinstance(
        coord_element, ScalarCoordinateElement
    ):
        raise ValueError(
            "Embedded surface Nitsche requires a shared scalar coordinate element."
        )
    coord_val, coord_grad = coord_element.tabulate(flat_pts)
    coord_val = coord_val.reshape((count, q_cap, -1)).astype(coordinates.dtype)
    coord_grad = coord_grad.reshape((count, q_cap, -1, dim)).astype(coordinates.dtype)
    cell_coords = coordinates[discretization.coordinate_dofs[block_index][local_cells]]
    phys_points = ein.contract("cqi,cid->cqd", coord_val, cell_coords)
    jacobian = ein.contract("cqir,cid->cqdr", coord_grad, cell_coords)
    inv_j, _, det, _, successful = cell_jacobian_inverse_and_measure(jacobian)
    bad = valid & (~successful | ~jnp.isfinite(det) | (det <= 0.0))
    det = eqx.error_if(
        det,
        jnp.any(bad),
        "Embedded surface Nitsche requires positive finite cell Jacobian.",
    )
    safe_inv_j = jnp.where(
        valid[..., None, None], inv_j, jnp.asarray(0.0, dtype=inv_j.dtype)
    )
    phys_weights = _apply_coordinate_measure(
        discretization, phys_points, phys_weights, coordinates
    )
    element = discretization.elements[field_index][block_index]
    raw_basis, raw_ref_grad = element.tabulate(flat_pts)
    basis = raw_basis.reshape((count, q_cap, -1)).astype(coordinates.dtype)
    ref_grad = raw_ref_grad.reshape((count, q_cap, -1, dim)).astype(coordinates.dtype)
    phys_grad = ein.contract("cqir,cqrd->cqid", ref_grad, safe_inv_j)
    return basis, phys_grad, phys_points, phys_weights, normals


def _evaluate_diffuse_nitsche_geometry(
    discretization: FiniteElementDiscretization,
    field_index: int,
    block_index: int,
    local_cells: Array,
    workset: CompiledWorkset,
    action: ExteriorNitscheAction,
    coordinates: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    if action.diffuse_plan is None or action.diffuse_sdf is None:
        raise ValueError("Diffuse-domain Nitsche requires diffuse_plan and diffuse_sdf.")
    if workset.reference is not None:
        ref_pts = workset.reference.volume_rule.points
        ref_wts = workset.reference.volume_rule.weights
    else:
        if workset.volume_points is None or workset.volume_weights is None:
            raise ValueError("Diffuse-domain Nitsche workset lost its cell quadrature.")
        ref_pts = workset.volume_points
        ref_wts = workset.volume_weights
    geometry = discretization.evaluate_block_geometry(
        action.field_name,
        block_index,
        coordinates,
        ref_pts,
        ref_wts,
    )
    phys_points = geometry.physical_points[local_cells]
    phys_grads = geometry.physical_gradients[local_cells]
    vol_weights = geometry.physical_weights[local_cells]
    basis = geometry.basis_values
    if basis.ndim > 2:
        basis = basis[local_cells]

    sdf = action.diffuse_sdf.astype(coordinates.dtype)
    dof_map = discretization.dof_maps[field_index]
    if sdf.shape[0] == coordinates.shape[0]:
        coord_element = discretization.coordinate_elements[block_index]
        if isinstance(
            coord_element, PerCellRestrictedCellGeometryElement
        ) or not isinstance(coord_element, ScalarCoordinateElement):
            raise ValueError(
                "Diffuse-domain Nitsche requires a shared scalar coordinate element."
            )
        coord_basis, coord_ref_grad = coord_element.tabulate(ref_pts)
        coord_dofs = discretization.coordinate_dofs[block_index][local_cells]
        cell_coords = coordinates[coord_dofs]
        jacobian = ein.contract("qir,cid->cqdr", coord_ref_grad, cell_coords)
        inv_j, _, _, _, _ = cell_jacobian_inverse_and_measure(jacobian)
        coord_phys_grad = ein.contract("qir,cqrd->cqid", coord_ref_grad, inv_j)
        cell_sdf = sdf[coord_dofs]
        diffuse = evaluate_diffuse_fields(
            action.diffuse_plan, cell_sdf, coord_basis, coord_phys_grad
        )
    elif sdf.shape[0] == dof_map.global_dof_count:
        dofs = dof_map.cell_dofs[block_index][local_cells]
        transforms = dof_map.cell_transforms[block_index][local_cells]
        cell_sdf = _apply_cell_transform_forward(transforms, sdf[dofs])
        diffuse = evaluate_diffuse_fields(
            action.diffuse_plan, cell_sdf, basis, phys_grads
        )
    else:
        raise ValueError(
            "diffuse_sdf length must match mesh coordinates or field DOF count."
        )
    active = jnp.asarray(workset.valid)[:, None] & diffuse.normal_defined
    eff_weights = jnp.where(
        active,
        vol_weights * diffuse.dirac.astype(vol_weights.dtype),
        jnp.asarray(0.0, dtype=vol_weights.dtype),
    )
    normals = diffuse.outward_normals.astype(coordinates.dtype)
    return basis, phys_grads, phys_points, eff_weights, normals


def _body_fitted_nitsche_eval(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: ExteriorNitscheAction,
    workset: CompiledWorkset,
    block_index: int,
    local_owners: Array,
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
    *,
    compute_tangent: bool,
) -> tuple[Array, Array, Array]:
    """Evaluate body-fitted Nitsche residual or local tangent per facet owner cell."""
    reference = workset.reference
    if reference is None:
        raise ValueError(
            "Body-fitted ExteriorNitscheAction requires a prepared finite-element reference."
        )
    dof_map = discretization.dof_maps[field_index]
    dofs = dof_map.cell_dofs[block_index][local_owners]
    transforms = dof_map.cell_transforms[block_index][local_owners]
    u_ref = _apply_cell_transform_forward(transforms, state[dofs])
    owner_local = jnp.asarray(workset.owner_local_entities, dtype=jnp.int32)
    valid = jnp.asarray(workset.valid)
    coord_routes = discretization.coordinate_dofs[block_index][local_owners]
    cell_coords = coordinates[coord_routes]

    width = dofs.shape[1]
    comp_count = prod(state.shape[1:]) if state.ndim > 1 else 1
    out_shape = (
        (local_owners.shape[0], width * comp_count, width * comp_count)
        if compute_tangent
        else u_ref.shape
    )
    accumulated = jnp.zeros(out_shape, dtype=u_ref.dtype)
    for local_facet, facet in enumerate(reference.facets):
        active = valid & (owner_local == local_facet)
        coord_basis, coord_grad = workset.coordinate_tabulations[local_facet]
        metric = FiniteElementMetricData(
            coord_basis,
            coord_grad,
            cell_coords,
            facet.weights,
        )
        facet_metric = FiniteElementFacetMetricData(metric, facet.normals, facet.weights)
        phys_weights = _apply_coordinate_measure(
            discretization,
            facet_metric.physical_points,
            facet_metric.physical_weights,
            coordinates,
        )
        phys_weights = jnp.where(
            active[:, None], phys_weights, jnp.asarray(0.0, dtype=phys_weights.dtype)
        )
        phys_grad = metric.physical_gradients(facet.basis_gradients)
        contrib = _batched_nitsche_local_and_tangent(
            u_ref,
            facet.basis_values,
            phys_grad,
            facet_metric.physical_points,
            phys_weights,
            facet_metric.normal,
            workset.entity_indices,
            workset.signature.support_id,
            workset.signature.entity_set_id,
            workset.signature.rule_id,
            "plus",
            action,
            context,
            compute_tangent=compute_tangent,
        )
        if compute_tangent:
            contrib = contrib.reshape(
                (local_owners.shape[0], width * comp_count, width * comp_count)
            )
        mask = active.reshape((active.shape[0],) + (1,) * (contrib.ndim - 1))
        accumulated = accumulated + jnp.where(
            mask, contrib, jnp.asarray(0.0, dtype=contrib.dtype)
        )
    return dofs, transforms, accumulated


def execute_exterior_nitsche_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: ExteriorNitscheAction,
    workset: CompiledWorkset,
    block_index: int,
    local_cells: Array,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    """Execute one workset of ``ExteriorNitscheAction`` across any of its 3 modes."""
    coordinates = _runtime_coordinates(context)
    dof_map = discretization.dof_maps[field_index]
    result = jnp.zeros_like(state)
    mode = action.geometry_mode
    match mode:
        case "exterior_facet":
            dofs, transforms, local_ref = _body_fitted_nitsche_eval(
                discretization,
                field_index,
                state,
                action,
                workset,
                block_index,
                local_cells,
                coordinates,
                context,
                compute_tangent=False,
            )
        case "embedded_surface":
            if action.surface_quadrature is None:
                raise RuntimeError("Embedded surface mode missing surface_quadrature.")
            dofs = dof_map.cell_dofs[block_index][local_cells]
            transforms = dof_map.cell_transforms[block_index][local_cells]
            u_ref = _apply_cell_transform_forward(transforms, state[dofs])
            basis, phys_grad, pts, wts, nrm = _evaluate_embedded_surface_geometry(
                discretization,
                field_index,
                block_index,
                local_cells,
                jnp.asarray(workset.owner_cells, dtype=jnp.int32),
                jnp.asarray(workset.valid),
                action.surface_quadrature,
                coordinates,
            )
            local_ref = _batched_nitsche_local_and_tangent(
                u_ref,
                basis,
                phys_grad,
                pts,
                wts,
                nrm,
                jnp.asarray(workset.owner_cells, dtype=jnp.int32),
                workset.signature.support_id,
                workset.signature.entity_set_id,
                workset.signature.rule_id,
                "none",
                action,
                context,
                compute_tangent=False,
            )
        case "diffuse_domain":
            dofs = dof_map.cell_dofs[block_index][local_cells]
            transforms = dof_map.cell_transforms[block_index][local_cells]
            u_ref = _apply_cell_transform_forward(transforms, state[dofs])
            basis, phys_grad, pts, wts, nrm = _evaluate_diffuse_nitsche_geometry(
                discretization,
                field_index,
                block_index,
                local_cells,
                workset,
                action,
                coordinates,
            )
            local_ref = _batched_nitsche_local_and_tangent(
                u_ref,
                basis,
                phys_grad,
                pts,
                wts,
                nrm,
                jnp.asarray(workset.owner_cells, dtype=jnp.int32),
                workset.signature.support_id,
                workset.signature.entity_set_id,
                workset.signature.rule_id,
                "none",
                action,
                context,
                compute_tangent=False,
            )
        case _:
            assert_never(mode)
    local_global = _apply_cell_transform_transpose(transforms, local_ref)
    return _scatter_local(result, dofs, local_global, accumulation)


def assemble_exterior_nitsche_block_tangents(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: ExteriorNitscheAction,
    worksets: tuple[CompiledWorkset, ...],
    context: FiniteElementExecutionContext,
    /,
) -> tuple[Array, ...]:
    """Assemble pre-``cell_transforms`` per-block cell tangent matrices for Nitsche."""
    coordinates = _runtime_coordinates(context)
    dof_map = discretization.dof_maps[field_index]
    comp_count = prod(dof_map.component_shape) if dof_map.component_shape else 1
    block_names = tuple(block.name for block in discretization.mesh.blocks)
    block_tensors = [
        jnp.zeros(
            (
                block.cell_count,
                dof_map.cell_dofs[idx].shape[1] * comp_count,
                dof_map.cell_dofs[idx].shape[1] * comp_count,
            ),
            dtype=state.dtype,
        )
        for idx, block in enumerate(discretization.mesh.blocks)
    ]
    mode = action.geometry_mode
    for workset in worksets:
        block_index = block_names.index(workset.signature.block_name)
        owners = jnp.asarray(workset.owner_cells, dtype=jnp.int32)
        local_cells = owners - _block_cell_offset(discretization, block_index)
        width = dof_map.cell_dofs[block_index].shape[1]
        match mode:
            case "exterior_facet":
                _, _, k_local = _body_fitted_nitsche_eval(
                    discretization,
                    field_index,
                    state,
                    action,
                    workset,
                    block_index,
                    local_cells,
                    coordinates,
                    context,
                    compute_tangent=True,
                )
            case "embedded_surface":
                if action.surface_quadrature is None:
                    raise RuntimeError(
                        "Embedded surface mode missing surface_quadrature."
                    )
                dofs = dof_map.cell_dofs[block_index][local_cells]
                transforms = dof_map.cell_transforms[block_index][local_cells]
                u_ref = _apply_cell_transform_forward(transforms, state[dofs])
                basis, phys_grad, pts, wts, nrm = _evaluate_embedded_surface_geometry(
                    discretization,
                    field_index,
                    block_index,
                    local_cells,
                    owners,
                    jnp.asarray(workset.valid),
                    action.surface_quadrature,
                    coordinates,
                )
                k_raw = _batched_nitsche_local_and_tangent(
                    u_ref,
                    basis,
                    phys_grad,
                    pts,
                    wts,
                    nrm,
                    owners,
                    workset.signature.support_id,
                    workset.signature.entity_set_id,
                    workset.signature.rule_id,
                    "none",
                    action,
                    context,
                    compute_tangent=True,
                )
                k_local = k_raw.reshape(
                    (local_cells.shape[0], width * comp_count, width * comp_count)
                )
            case "diffuse_domain":
                dofs = dof_map.cell_dofs[block_index][local_cells]
                transforms = dof_map.cell_transforms[block_index][local_cells]
                u_ref = _apply_cell_transform_forward(transforms, state[dofs])
                basis, phys_grad, pts, wts, nrm = _evaluate_diffuse_nitsche_geometry(
                    discretization,
                    field_index,
                    block_index,
                    local_cells,
                    workset,
                    action,
                    coordinates,
                )
                k_raw = _batched_nitsche_local_and_tangent(
                    u_ref,
                    basis,
                    phys_grad,
                    pts,
                    wts,
                    nrm,
                    owners,
                    workset.signature.support_id,
                    workset.signature.entity_set_id,
                    workset.signature.rule_id,
                    "none",
                    action,
                    context,
                    compute_tangent=True,
                )
                k_local = k_raw.reshape(
                    (local_cells.shape[0], width * comp_count, width * comp_count)
                )
            case _:
                assert_never(mode)
        block_tensors[block_index] = (
            block_tensors[block_index].at[local_cells].add(k_local)
        )
    return tuple(block_tensors)


def _facet_axis_indices(vertex_count: int, /) -> tuple[int, ...]:
    if vertex_count == 2:
        return (1,)
    if vertex_count == 3:
        return (1, 2)
    if vertex_count == 4:
        return (1, 3)
    raise ValueError(f"Unsupported facet vertex count {vertex_count} for ghost penalty.")


def _evaluate_cell_side_gradients(
    discretization: FiniteElementDiscretization,
    field_index: int,
    block_index: int,
    local_cells: Array,
    ref_points: Array,
    coordinates: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate physical points, inverse Jacobians, determinants, and basis gradients."""
    count, q_count, dim = ref_points.shape
    flat_pts = ref_points.reshape((count * q_count, dim))
    coord_element = discretization.coordinate_elements[block_index]
    if isinstance(coord_element, PerCellRestrictedCellGeometryElement) or not isinstance(
        coord_element, ScalarCoordinateElement
    ):
        raise ValueError(
            "GhostPenaltyFacetAction requires a shared scalar coordinate element."
        )
    coord_val, coord_grad = coord_element.tabulate(flat_pts)
    coord_val = coord_val.reshape((count, q_count, -1)).astype(coordinates.dtype)
    coord_grad = coord_grad.reshape((count, q_count, -1, dim)).astype(coordinates.dtype)
    cell_coords = coordinates[discretization.coordinate_dofs[block_index][local_cells]]
    phys_points = ein.contract("fqi,fid->fqd", coord_val, cell_coords)
    jacobian = ein.contract("fqir,fid->fqdr", coord_grad, cell_coords)
    inv_j, _, det, _, successful = cell_jacobian_inverse_and_measure(jacobian)
    det = eqx.error_if(
        det,
        jnp.any(~successful | ~jnp.isfinite(det) | (det <= 0.0)),
        "GhostPenaltyFacetAction requires positive finite cell Jacobians.",
    )
    element = discretization.elements[field_index][block_index]
    _, raw_ref_grad = element.tabulate(flat_pts)
    ref_grad = raw_ref_grad.reshape((count, q_count, -1, dim)).astype(coordinates.dtype)
    phys_grad = ein.contract("fqir,fqrd->fqid", ref_grad, inv_j)
    return phys_points, inv_j, det, phys_grad


class _GhostFacetTables(NamedTuple):
    owner_fverts: Array
    neighbor_fverts: Array
    owner_ref_pts_table: Array
    owner_ref_nrm_table: Array
    neighbor_ref_pts_table: Array
    neighbor_fcorners_table: Array
    ref_corner_params: Array
    axis_idx: Array
    local_owners: Array
    local_neighbors: Array
    owner_local: Array
    neighbor_local: Array
    dofs_p: Array
    dofs_m: Array


def _prepare_ghost_facet_reference_tables(
    discretization: FiniteElementDiscretization,
    field_index: int,
    owner_block_idx: int,
    neighbor_block_idx: int,
    owner_block: CellBlock,
    neighbor_block: CellBlock,
    workset: CompiledWorkset,
    owner_params: Array,
    dtype: DTypeLike,
    /,
) -> _GhostFacetTables:
    """Build compile-time reference facet embeddings and matched DOF index routes."""
    dim = owner_block.topological_dimension
    with jax.ensure_compile_time_eval():
        owner_top = reference_cell_topology(owner_block.cell_kind)
        neighbor_top = reference_cell_topology(neighbor_block.cell_kind)
        owner_fverts = jnp.asarray(owner_top.entities[dim - 1], dtype=jnp.int32)
        neighbor_fverts = jnp.asarray(neighbor_top.entities[dim - 1], dtype=jnp.int32)
        owner_ref_pts_list = []
        owner_ref_nrm_list = []
        for lf in range(owner_fverts.shape[0]):
            pts_lf, nrm_lf = reference_facet_embedding(
                owner_block.cell_kind, lf, owner_params
            )
            owner_ref_pts_list.append(pts_lf.astype(dtype))
            owner_ref_nrm_list.append(nrm_lf.astype(dtype))
        owner_ref_pts_table = jnp.stack(owner_ref_pts_list, axis=0)
        owner_ref_nrm_table = jnp.stack(owner_ref_nrm_list, axis=0)
        neighbor_ref_pts_list = []
        for lf in range(neighbor_fverts.shape[0]):
            pts_nb, _ = reference_facet_embedding(
                neighbor_block.cell_kind, lf, owner_params
            )
            neighbor_ref_pts_list.append(pts_nb.astype(dtype))
        neighbor_ref_pts_table = jnp.stack(neighbor_ref_pts_list, axis=0)
        neighbor_ref_verts = jnp.asarray(neighbor_top.vertices, dtype=dtype)
        neighbor_fcorners_table = neighbor_ref_verts[neighbor_fverts]
        facet_shape = _reference_facet_shape(owner_block.cell_kind, 0)
        ref_corner_params = jnp.asarray(
            _facet_corner_parameters(facet_shape), dtype=dtype
        )
        axis_idx = jnp.asarray(
            _facet_axis_indices(owner_fverts.shape[1]), dtype=jnp.int32
        )
        owner_offset = _block_cell_offset(discretization, owner_block_idx)
        neighbor_offset = _block_cell_offset(discretization, neighbor_block_idx)
        local_owners = jnp.asarray(workset.owner_cells, dtype=jnp.int32) - owner_offset
        local_neighbors = (
            jnp.asarray(workset.neighbor_cells, dtype=jnp.int32) - neighbor_offset
        )
        owner_local = jnp.asarray(workset.owner_local_entities, dtype=jnp.int32)
        neighbor_local = jnp.asarray(workset.neighbor_local_entities, dtype=jnp.int32)
        dof_map = discretization.dof_maps[field_index]
        dofs_p = dof_map.cell_dofs[owner_block_idx][local_owners]
        dofs_m = dof_map.cell_dofs[neighbor_block_idx][local_neighbors]
    return _GhostFacetTables(
        owner_fverts=owner_fverts,
        neighbor_fverts=neighbor_fverts,
        owner_ref_pts_table=owner_ref_pts_table,
        owner_ref_nrm_table=owner_ref_nrm_table,
        neighbor_ref_pts_table=neighbor_ref_pts_table,
        neighbor_fcorners_table=neighbor_fcorners_table,
        ref_corner_params=ref_corner_params,
        axis_idx=axis_idx,
        local_owners=local_owners,
        local_neighbors=local_neighbors,
        owner_local=owner_local,
        neighbor_local=neighbor_local,
        dofs_p=dofs_p,
        dofs_m=dofs_m,
    )


def _match_neighbor_facet_reference_points(
    owner_block: CellBlock,
    neighbor_block: CellBlock,
    tables: _GhostFacetTables,
    owner_params: Array,
    workset: CompiledWorkset,
    /,
) -> Array:
    """Map owner facet quadrature points into matched neighbor cell reference coordinates."""
    if workset.neighbor_trace_permutations.shape[1] != 0:
        supplied = jnp.asarray(workset.neighbor_trace_permutations, dtype=jnp.int32)
        if supplied.shape[1] != owner_params.shape[0]:
            raise ValueError(
                "GhostPenaltyFacetAction neighbor_trace_permutations width must match "
                "the facet quadrature rule point count."
            )
        neighbor_unpermuted = tables.neighbor_ref_pts_table[tables.neighbor_local]
        return jnp.take_along_axis(neighbor_unpermuted, supplied[:, :, None], axis=1)
    owner_gverts = jnp.asarray(owner_block.vertices, dtype=jnp.int32)[
        tables.local_owners[:, None], tables.owner_fverts[tables.owner_local]
    ]
    neighbor_gverts = jnp.asarray(neighbor_block.vertices, dtype=jnp.int32)[
        tables.local_neighbors[:, None], tables.neighbor_fverts[tables.neighbor_local]
    ]
    eq_mat = owner_gverts[:, :, None] == neighbor_gverts[:, None, :]
    eq_int = eq_mat.astype(jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    bijection_ok = jnp.all(
        jnp.sum(eq_int, axis=-1, dtype=jnp.int32) == one, axis=-1
    ) & jnp.all(jnp.sum(eq_int, axis=-2, dtype=jnp.int32) == one, axis=-1)
    valid_mask = jnp.asarray(workset.valid, dtype=jnp.bool_)
    perm = eqx.error_if(
        jnp.argmax(eq_mat, axis=-1),
        jnp.any(valid_mask & ~bijection_ok),
        "GhostPenaltyFacetAction requires matched facet vertices or explicit "
        "neighbor_trace_permutations.",
    )
    mapped_corners = tables.ref_corner_params[perm]
    param_axes = mapped_corners[:, tables.axis_idx, :] - mapped_corners[:, 0:1, :]
    neighbor_params = mapped_corners[:, 0:1, :] + ein.contract(
        "qa,fab->fqb", owner_params, param_axes
    )
    nc = tables.neighbor_fcorners_table[tables.neighbor_local]
    nc_axes = nc[:, tables.axis_idx, :] - nc[:, 0:1, :]
    return nc[:, 0:1, :] + ein.contract("fqb,fbd->fqd", neighbor_params, nc_axes)


def _ghost_penalty_facet_data(
    discretization: FiniteElementDiscretization,
    field_index: int,
    action: GhostPenaltyFacetAction,
    workset: CompiledWorkset,
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Compute matched owner/neighbor normal-derivative basis tables and weights."""
    if action.order > 1:
        raise ValueError(
            "GhostPenaltyFacetAction currently supports order=1 normal-gradient jumps; "
            "higher-order Hessian tabulations are not supported."
        )
    block_names = tuple(block.name for block in discretization.mesh.blocks)
    owner_block_idx = block_names.index(workset.signature.block_name)
    neighbor_block_name = workset.signature.neighbor_block_name
    if neighbor_block_name is None:
        raise ValueError("GhostPenaltyFacetAction workset is missing neighbor block.")
    neighbor_block_idx = block_names.index(neighbor_block_name)
    owner_block = discretization.mesh.blocks[owner_block_idx]
    neighbor_block = discretization.mesh.blocks[neighbor_block_idx]
    if not isinstance(owner_block, CellBlock) or not isinstance(
        neighbor_block, CellBlock
    ):
        raise ValueError("GhostPenaltyFacetAction requires fixed-cell CellBlock meshes.")
    dim = owner_block.topological_dimension
    if dim not in (2, 3):
        raise ValueError("GhostPenaltyFacetAction supports 2D and 3D meshes.")

    from .._finite_element_variational import _reference_rule_data
    from ._lowering import _default_facet_rule

    rule = dict(action.rules).get(
        owner_block.name, _default_facet_rule(owner_block.cell_kind)
    )
    rule_data = _reference_rule_data(rule)
    owner_params = jnp.asarray(rule_data.points, dtype=coordinates.dtype)
    rule_weights = jnp.asarray(rule_data.weights, dtype=coordinates.dtype)
    tables = _prepare_ghost_facet_reference_tables(
        discretization,
        field_index,
        owner_block_idx,
        neighbor_block_idx,
        owner_block,
        neighbor_block,
        workset,
        owner_params,
        coordinates.dtype,
    )
    owner_ref_pts = tables.owner_ref_pts_table[tables.owner_local]
    owner_ref_nrm = tables.owner_ref_nrm_table[tables.owner_local]
    neighbor_ref_pts = _match_neighbor_facet_reference_points(
        owner_block, neighbor_block, tables, owner_params, workset
    )

    phys_pts_plus, inv_j_plus, det_plus, grad_plus = _evaluate_cell_side_gradients(
        discretization,
        field_index,
        owner_block_idx,
        tables.local_owners,
        owner_ref_pts,
        coordinates,
    )
    _, _, _, grad_minus = _evaluate_cell_side_gradients(
        discretization,
        field_index,
        neighbor_block_idx,
        tables.local_neighbors,
        neighbor_ref_pts,
        coordinates,
    )
    scaled_nrm = ein.contract(
        "fq,fqrd,fqr->fqd", jnp.abs(det_plus), inv_j_plus, owner_ref_nrm
    )
    surf_jac = jnp.linalg.norm(scaled_nrm, axis=-1)
    surf_jac = eqx.error_if(
        surf_jac,
        jnp.any(~jnp.isfinite(surf_jac) | (surf_jac <= 0.0)),
        "GhostPenaltyFacetAction requires positive finite facet measure.",
    )
    n_plus = scaled_nrm / surf_jac[..., None]
    geom_weights = surf_jac * rule_weights[None, :]
    facet_measure = jnp.sum(geom_weights, axis=-1)
    h_facet = facet_measure if dim == 2 else jnp.power(facet_measure, 1.0 / (dim - 1))
    facet_weights = _apply_coordinate_measure(
        discretization, phys_pts_plus, geom_weights, coordinates
    )
    gamma = _evaluate_coefficient_batch(
        action.penalty,
        phys_pts_plus,
        context,
        entity_indices=workset.entity_indices,
        support_id=workset.signature.support_id,
        entity_set_id=workset.signature.entity_set_id,
        rule_id=workset.signature.rule_id,
        side="plus",
        value_shape=(),
    )
    valid_mask = jnp.asarray(workset.valid, dtype=jnp.bool_)[:, None]
    gamma = eqx.error_if(
        gamma,
        jnp.any(valid_mask & (~jnp.isfinite(gamma) | (gamma < 0.0))),
        "GhostPenaltyFacetAction requires finite non-negative penalty.",
    )
    weights = jnp.where(
        valid_mask,
        facet_weights * h_facet[:, None] * gamma,
        jnp.asarray(0.0, dtype=facet_weights.dtype),
    )
    dn_plus = ein.contract("fqid,fqd->fqi", grad_plus, n_plus)
    dn_minus = ein.contract("fqjd,fqd->fqj", grad_minus, n_plus)
    dof_map = discretization.dof_maps[field_index]
    return (
        tables.dofs_p,
        tables.dofs_m,
        dof_map.cell_transforms[owner_block_idx][tables.local_owners],
        dof_map.cell_transforms[neighbor_block_idx][tables.local_neighbors],
        dn_plus,
        dn_minus,
        weights,
    )


def execute_ghost_penalty_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: GhostPenaltyFacetAction,
    workset: CompiledWorkset,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    """Execute one workset of ``GhostPenaltyFacetAction``."""
    coordinates = _runtime_coordinates(context)
    dofs_p, dofs_m, t_p, t_m, dn_p, dn_m, weights = _ghost_penalty_facet_data(
        discretization, field_index, action, workset, coordinates, context
    )
    u_p = _apply_cell_transform_forward(t_p, state[dofs_p])
    u_m = _apply_cell_transform_forward(t_m, state[dofs_m])
    jump = ein.contract("fqi,fi...->fq...", dn_p, u_p) - ein.contract(
        "fqj,fj...->fq...", dn_m, u_m
    )
    r_p = _apply_cell_transform_transpose(
        t_p, ein.contract("fq,fq...,fqi->fi...", weights, jump, dn_p)
    )
    r_m = _apply_cell_transform_transpose(
        t_m, -ein.contract("fq,fq...,fqj->fj...", weights, jump, dn_m)
    )
    result = jnp.zeros_like(state)
    result = _scatter_local(result, dofs_p, r_p, accumulation)
    return _scatter_local(result, dofs_m, r_m, accumulation)


def assemble_ghost_penalty_sparse_operator(
    discretization: FiniteElementDiscretization,
    field_index: int,
    action: GhostPenaltyFacetAction,
    worksets: tuple[CompiledWorkset, ...],
    context: FiniteElementExecutionContext,
    /,
) -> SparseCoordinateOperator:
    """Assemble exact symmetric PSD sparse operator with 2x2 facet block couplings."""
    coordinates = _runtime_coordinates(context)
    dof_map = discretization.dof_maps[field_index]
    field_space = discretization.field_spaces[field_index].vector_space
    comp_count = prod(dof_map.component_shape) if dof_map.component_shape else 1
    total_size = dof_map.global_dof_count * comp_count
    source_parts: list[Array] = []
    target_parts: list[Array] = []
    value_parts: list[Array] = []

    for workset in worksets:
        dofs_p, dofs_m, t_p, t_m, dn_p, dn_m, weights = _ghost_penalty_facet_data(
            discretization, field_index, action, workset, coordinates, context
        )
        k_pp = ein.contract("fq,fqi,fqj->fij", weights, dn_p, dn_p)
        k_pm = -ein.contract("fq,fqi,fqj->fij", weights, dn_p, dn_m)
        k_mp = -ein.contract("fq,fqi,fqj->fij", weights, dn_m, dn_p)
        k_mm = ein.contract("fq,fqi,fqj->fij", weights, dn_m, dn_m)
        blocks = (
            (dofs_p, dofs_p, ein.contract("fai,fab,fbj->fij", t_p, k_pp, t_p)),
            (dofs_p, dofs_m, ein.contract("fai,fab,fbj->fij", t_p, k_pm, t_m)),
            (dofs_m, dofs_p, ein.contract("fai,fab,fbj->fij", t_m, k_mp, t_p)),
            (dofs_m, dofs_m, ein.contract("fai,fab,fbj->fij", t_m, k_mm, t_m)),
        )
        with jax.ensure_compile_time_eval():
            comp_offsets = jnp.arange(comp_count, dtype=jnp.int32)
        for row_dofs, col_dofs, block_vals in blocks:
            with jax.ensure_compile_time_eval():
                f_count, r_w, c_w = block_vals.shape
                flat_rows = row_dofs[..., None] * comp_count + comp_offsets[None, None, :]
                flat_cols = col_dofs[..., None] * comp_count + comp_offsets[None, None, :]
                target_parts.append(
                    jnp.broadcast_to(
                        flat_rows[:, :, None, :], (f_count, r_w, c_w, comp_count)
                    ).reshape((-1,))
                )
                source_parts.append(
                    jnp.broadcast_to(
                        flat_cols[:, None, :, :], (f_count, r_w, c_w, comp_count)
                    ).reshape((-1,))
                )
            value_parts.append(
                jnp.broadcast_to(
                    block_vals[..., None], (block_vals.shape + (comp_count,))
                ).reshape((-1,))
            )

    with jax.ensure_compile_time_eval():
        if source_parts:
            relation = EdgeRelation(
                jnp.concatenate(source_parts),
                jnp.concatenate(target_parts),
                source_size=total_size,
                target_size=total_size,
            )
        else:
            relation = EdgeRelation(
                jnp.empty((0,), dtype=jnp.int32),
                jnp.empty((0,), dtype=jnp.int32),
                source_size=total_size,
                target_size=total_size,
            )
    coefficients = (
        jnp.concatenate(value_parts).astype(discretization.coefficient_dtype)
        if value_parts
        else jnp.empty((0,), dtype=discretization.coefficient_dtype)
    )
    return SparseCoordinateOperator(
        relation,
        coefficients,
        source=field_space,
        target=field_space,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        ),
        operator_id=canonical_fingerprint(
            {
                "kind": "ghost-penalty-sparse-operator",
                "action": action.action_id,
                "domain": action.domain.domain_id,
                "field": action.field_name,
            }
        ),
    )


__all__ = [
    "ExteriorNitscheAction",
    "ExteriorNitscheVariant",
    "GhostPenaltyFacetAction",
    "NitscheGeometryMode",
    "NitscheNormalProjector",
    "NitscheProjectorMode",
    "NitscheSymmetryTangentMode",
    "assemble_exterior_nitsche_block_tangents",
    "assemble_ghost_penalty_sparse_operator",
    "diffusion_nitsche_flux",
    "execute_exterior_nitsche_residual",
    "execute_ghost_penalty_residual",
    "linear_elasticity_nitsche_flux",
    "normal_projector",
]
