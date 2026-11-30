#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from typing import assert_never, final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...equations import (
    CellResidualAction,
    finite_element_form_from_functional,
    FiniteElementForm,
)
from ...equations.fem._volumetric import (
    _SupportBoundLocalDensity,
    FBarHyperelasticKernel,
    FiniteElementVolumetricStabilizationPlan,
    SpatialNeoHookeanModuli,
)
from ...operators.mechanics import (
    decoupled_neo_hookean_reference_energy,
    decoupled_neo_hookean_reference_energy_from_moduli,
    neo_hookean_first_piola,
    neo_hookean_reference_energy,
    neo_hookean_reference_energy_from_moduli,
    NeoHookeanFormulation,
    NeoHookeanParameters,
)
from ...typing import parse
from ...variational import (
    FieldJetSpec,
    Functional,
    FunctionalContext,
    LocalFieldJet,
    LocalGeometry,
    LocalIntegralTerm,
)


def _neo_hookean_density_id(
    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli,
    formulation: NeoHookeanFormulation,
    /,
) -> str:
    if isinstance(parameters, SpatialNeoHookeanModuli):
        return canonical_fingerprint(
            {
                "kind": "neo-hookean-reference-energy",
                "formulation": formulation,
                "moduli_id": parameters.moduli_id,
            }
        )
    match formulation:
        case "coupled_log":
            return canonical_fingerprint(
                {
                    "kind": "neo-hookean-reference-energy",
                    "shear_modulus": float(parameters.shear_modulus),
                    "lame_lambda": float(parameters.lame_lambda),
                }
            )
        case "decoupled_isochoric":
            return canonical_fingerprint(
                {
                    "kind": "neo-hookean-reference-energy",
                    "formulation": formulation,
                    "shear_modulus": float(parameters.shear_modulus),
                    "lame_lambda": float(parameters.lame_lambda),
                }
            )
        case _ as unreachable:
            assert_never(unreachable)


def _evaluate_neo_hookean_energy(
    deformation: Array,
    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli,
    formulation: NeoHookeanFormulation,
    geometry: LocalGeometry,
    context: FunctionalContext,
    /,
    *,
    support_id: str | None = None,
    entity_set_id: str | None = None,
    rule_id: str | None = None,
) -> Array:
    if isinstance(parameters, NeoHookeanParameters):
        match formulation:
            case "coupled_log":
                return neo_hookean_reference_energy(deformation, parameters)
            case "decoupled_isochoric":
                return decoupled_neo_hookean_reference_energy(deformation, parameters)
            case _ as unreachable:
                assert_never(unreachable)
    shear, lame_lambda, bulk = parameters.evaluate_lame_and_bulk(
        geometry.points,
        context.user_args,
        entity_indices=geometry.entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
    )
    match formulation:
        case "coupled_log":
            return neo_hookean_reference_energy_from_moduli(
                deformation, shear, lame_lambda
            )
        case "decoupled_isochoric":
            return decoupled_neo_hookean_reference_energy_from_moduli(
                deformation, shear, bulk
            )
        case _ as unreachable:
            assert_never(unreachable)


@final
class _NeoHookeanEnergyDensity(_SupportBoundLocalDensity):
    """Support-aware Neo-Hookean stored-energy density callable."""

    field_name: str = eqx.field(static=True)
    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli
    formulation: NeoHookeanFormulation = eqx.field(static=True)

    def evaluate_on_support(
        self,
        fields: Mapping[str, LocalFieldJet],
        geometry: LocalGeometry,
        context: FunctionalContext,
        /,
        *,
        support_id: str | None = None,
        entity_set_id: str | None = None,
        rule_id: str | None = None,
    ) -> Array:
        gradient = fields[self.field_name].gradient
        if gradient is None:
            raise ValueError("Neo-Hookean density requires a displacement gradient.")
        if (
            gradient.ndim < 2
            or gradient.shape[-1] != gradient.shape[-2]
            or gradient.shape[-1] not in (2, 3)
        ):
            raise ValueError(
                "Neo-Hookean displacement gradients must end in a 2x2 or 3x3 square matrix."
            )
        dimension = gradient.shape[-1]
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=gradient.dtype),
            gradient.shape,
        )
        deformation = identity + gradient
        return _evaluate_neo_hookean_energy(
            deformation,
            self.parameters,
            self.formulation,
            geometry,
            context,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
        )

    def __call__(
        self,
        fields: Mapping[str, LocalFieldJet],
        geometry: LocalGeometry,
        context: FunctionalContext,
    ) -> Array:
        return self.evaluate_on_support(fields, geometry, context)


def neo_hookean_functional(
    field_name: str,
    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli,
    /,
    *,
    region: str = "body",
    functional_id: str = "neo-hookean-equilibrium",
    formulation: NeoHookeanFormulation = "coupled_log",
) -> Functional:
    """Build one representation-independent stored-energy functional."""
    if not isinstance(parameters, (NeoHookeanParameters, SpatialNeoHookeanModuli)):
        raise TypeError(
            "parameters must be NeoHookeanParameters or SpatialNeoHookeanModuli."
        )
    field = str(field_name)
    if not field:
        raise ValueError("field_name must be non-empty.")
    formulation_ = parse(formulation, NeoHookeanFormulation, "formulation")
    density = _NeoHookeanEnergyDensity(field, parameters, formulation_)

    return Functional(
        functional_id,
        (
            LocalIntegralTerm(
                "stored-energy",
                region=region,
                fields=(FieldJetSpec(field, gradient=True),),
                density=density,
                density_id=_neo_hookean_density_id(parameters, formulation_),
            ),
        ),
        variable_fields=(field,),
    )


def neo_hookean_form(
    field_name: str,
    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli,
    /,
    *,
    form_id: str = "neo-hookean-equilibrium",
    formulation: NeoHookeanFormulation = "coupled_log",
    stabilization: FiniteElementVolumetricStabilizationPlan | None = None,
) -> FiniteElementForm:
    if not isinstance(parameters, (NeoHookeanParameters, SpatialNeoHookeanModuli)):
        raise TypeError(
            "parameters must be NeoHookeanParameters or SpatialNeoHookeanModuli."
        )
    field = str(field_name)
    if not field:
        raise ValueError("field_name must be non-empty.")
    formulation_ = parse(formulation, NeoHookeanFormulation, "formulation")
    if stabilization is None:
        plan = FiniteElementVolumetricStabilizationPlan("none")
    elif isinstance(stabilization, FiniteElementVolumetricStabilizationPlan):
        plan = stabilization
    else:
        raise TypeError(
            "stabilization must be FiniteElementVolumetricStabilizationPlan or None."
        )
    match plan.kind:
        case "none":
            functional = neo_hookean_functional(
                field,
                parameters,
                functional_id=form_id,
                formulation=formulation_,
            )
            return finite_element_form_from_functional(
                functional,
                {field: field},
                {"body": None},
                form_id=form_id,
            )
        case "f_bar":
            return FiniteElementForm(
                form_id,
                (field,),
                (
                    CellResidualAction(
                        field,
                        (field,),
                        FBarHyperelasticKernel(
                            parameters,
                            formulation=formulation_,
                            stabilization=plan,
                        ),
                        action_id="neo-hookean-f-bar",
                    ),
                ),
            )
        case "b_bar":
            raise ValueError(
                "B-bar volumetric stabilization applies to small-strain linear "
                "elasticity; use F-bar for finite-strain neo-Hookean hyperelasticity."
            )
        case _ as unreachable:
            assert_never(unreachable)


class J2PlasticityParameters(StrictModule, NonTrainableState):
    shear_modulus: Array
    bulk_modulus: Array
    yield_stress: Array
    hardening_modulus: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        yield_stress: ArrayLike,
        hardening_modulus: ArrayLike,
        /,
    ) -> None:
        values = tuple(
            jnp.asarray(value)
            for value in (
                shear_modulus,
                bulk_modulus,
                yield_stress,
                hardening_modulus,
            )
        )
        if any(value.shape != () or not bool(jnp.isfinite(value)) for value in values):
            raise ValueError("J2 parameters must be finite scalars.")
        if any(value <= 0.0 for value in values[:3]) or values[3] < 0.0:
            raise ValueError("J2 moduli/yield data are inadmissible.")
        (
            self.shear_modulus,
            self.bulk_modulus,
            self.yield_stress,
            self.hardening_modulus,
        ) = values


class J2PlasticityState(StrictModule):
    plastic_strain: Array
    equivalent_plastic_strain: Array

    def __init__(
        self,
        plastic_strain: ArrayLike,
        equivalent_plastic_strain: ArrayLike,
        /,
    ) -> None:
        plastic = jnp.asarray(plastic_strain)
        equivalent = jnp.asarray(equivalent_plastic_strain)
        if plastic.shape[-2:] != (3, 3) or equivalent.shape != plastic.shape[:-2]:
            raise ValueError("J2 state shapes are incompatible.")
        self.plastic_strain = plastic
        self.equivalent_plastic_strain = equivalent


class J2PlasticityUpdate(StrictModule):
    stress: Array
    state: J2PlasticityState
    yielded: Array
    plastic_increment: Array


def j2_radial_return(
    strain: ArrayLike,
    state: J2PlasticityState,
    parameters: J2PlasticityParameters,
    /,
) -> J2PlasticityUpdate:
    strain_ = jnp.asarray(strain)
    if strain_.shape[-2:] != (3, 3):
        raise ValueError("J2 strain must end in 3x3.")
    identity = jnp.eye(3, dtype=strain_.dtype)
    elastic = strain_ - state.plastic_strain
    trace = jnp.trace(elastic, axis1=-2, axis2=-1)
    deviatoric_strain = elastic - trace[..., None, None] * identity / 3.0
    trial_deviator = 2.0 * parameters.shear_modulus * deviatoric_strain
    trial_norm = jnp.sqrt(jnp.sum(trial_deviator**2, axis=(-2, -1)))
    equivalent_stress = jnp.sqrt(1.5) * trial_norm
    current_yield = parameters.yield_stress + parameters.hardening_modulus * (
        state.equivalent_plastic_strain
    )
    yielded = equivalent_stress > current_yield
    denominator = 3.0 * parameters.shear_modulus + parameters.hardening_modulus
    increment = jnp.where(yielded, (equivalent_stress - current_yield) / denominator, 0.0)
    direction = trial_deviator / jnp.maximum(
        trial_norm[..., None, None], jnp.finfo(strain_.dtype).tiny
    )
    plastic_increment = 1.5 * increment[..., None, None] * direction
    plastic_strain = state.plastic_strain + plastic_increment
    equivalent_plastic = state.equivalent_plastic_strain + increment
    corrected_deviator = (
        trial_deviator - 2.0 * parameters.shear_modulus * plastic_increment
    )
    pressure = parameters.bulk_modulus * trace
    stress = corrected_deviator + pressure[..., None, None] * identity
    return J2PlasticityUpdate(
        stress=stress,
        state=J2PlasticityState(plastic_strain, equivalent_plastic),
        yielded=yielded,
        plastic_increment=increment,
    )


__all__ = [
    "J2PlasticityParameters",
    "J2PlasticityState",
    "J2PlasticityUpdate",
    "NeoHookeanParameters",
    "j2_radial_return",
    "neo_hookean_first_piola",
    "neo_hookean_reference_energy",
    "neo_hookean_form",
    "neo_hookean_functional",
]
