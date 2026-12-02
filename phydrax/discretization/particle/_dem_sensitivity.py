#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, Callable, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.typing import PyTree

from ..._differentiation import (
    branch_policy_contract,
    BranchDifferentiationPolicy,
    DerivativeContract,
    DerivativeSurface,
)
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._dem import DEMDiagnostics


if TYPE_CHECKING:
    from ...equations._dem_material import DEMMaterialTable


class DEMTrainableMaterialParameters(StrictModule):
    """Unconstrained continuous coordinates for one static DEM material schema."""

    log_young_modulus: Array
    poisson_coordinate: Array
    restitution_coordinate: Array
    friction_coordinate: Array
    material_count: int = eqx.field(static=True)
    parameter_schema_id: str = eqx.field(static=True)

    @classmethod
    def from_materials(
        cls, materials: DEMMaterialTable, /
    ) -> DEMTrainableMaterialParameters:
        young = jnp.asarray(materials.young_modulus)
        poisson = jnp.asarray(materials.poisson_ratio)
        restitution = jnp.asarray(materials.restitution)
        friction = jnp.asarray(materials.friction)
        poisson_unit = jnp.clip((poisson + 1.0) / 1.5, 1.0e-12, 1.0 - 1.0e-12)
        restitution_unit = jnp.clip(restitution, 1.0e-12, 1.0 - 1.0e-12)
        friction_safe = jnp.maximum(friction, 1.0e-12)
        return cls(
            jnp.log(young),
            jnp.log(poisson_unit) - jnp.log1p(-poisson_unit),
            jnp.log(restitution_unit) - jnp.log1p(-restitution_unit),
            jnp.log(jnp.expm1(friction_safe)),
            int(materials.material_count),
            canonical_fingerprint(
                {
                    "kind": "dem-trainable-material-parameters",
                    "material_id": materials.material_id,
                    "material_count": int(materials.material_count),
                    "shapes": {
                        "young": list(young.shape),
                        "poisson": list(poisson.shape),
                        "restitution": list(restitution.shape),
                        "friction": list(friction.shape),
                    },
                }
            ),
        )

    def apply(self, materials: DEMMaterialTable, /) -> DEMMaterialTable:
        if int(materials.material_count) != self.material_count:
            raise ValueError("Trainable parameters do not match material count.")
        young = jnp.exp(self.log_young_modulus)
        poisson = -1.0 + 1.5 * jax.nn.sigmoid(self.poisson_coordinate)
        restitution_coordinate = 0.5 * (
            self.restitution_coordinate + self.restitution_coordinate.T
        )
        friction_coordinate = 0.5 * (
            self.friction_coordinate + self.friction_coordinate.T
        )
        restitution = jax.nn.sigmoid(restitution_coordinate)
        friction = jax.nn.softplus(friction_coordinate)
        return eqx.tree_at(
            lambda table: (
                table.young_modulus,
                table.poisson_ratio,
                table.restitution,
                table.friction,
            ),
            materials,
            (young, poisson, restitution, friction),
        )


class DEMSensitivityPolicy(StrictModule, NonTrainableState):
    mode: BranchDifferentiationPolicy = eqx.field(static=True)
    activation_margin: float = eqx.field(static=True)
    no_tension_margin: float = eqx.field(static=True)
    friction_margin: float = eqx.field(static=True)
    frame_margin: float = eqx.field(static=True)
    cohesion_birth_margin: float = eqx.field(static=True)
    cohesion_rupture_margin: float = eqx.field(static=True)
    rolling_yield_margin: float = eqx.field(static=True)
    torsional_yield_margin: float = eqx.field(static=True)
    acceptance_margin: float = eqx.field(static=True)
    neighborhood_margin: float = eqx.field(static=True)
    perturbation_scale: float = eqx.field(static=True)
    derivative_contract: DerivativeContract
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: BranchDifferentiationPolicy = BranchDifferentiationPolicy.BRANCHWISE,
        activation_margin: float = 1.0e-8,
        no_tension_margin: float = 1.0e-8,
        friction_margin: float = 1.0e-8,
        frame_margin: float = 1.0e-8,
        cohesion_birth_margin: float = 1.0e-8,
        cohesion_rupture_margin: float = 1.0e-8,
        rolling_yield_margin: float = 1.0e-8,
        torsional_yield_margin: float = 1.0e-8,
        acceptance_margin: float = 1.0e-8,
        neighborhood_margin: float = 1.0e-8,
        perturbation_scale: float = 1.0e-8,
    ) -> None:
        if not isinstance(mode, BranchDifferentiationPolicy):
            raise TypeError("mode must be a BranchDifferentiationPolicy.")
        match mode:
            case (
                BranchDifferentiationPolicy.BRANCHWISE
                | BranchDifferentiationPolicy.SMOOTH_SURROGATE
                | BranchDifferentiationPolicy.EVENT_AWARE
            ):
                pass
            case _:
                raise ValueError(
                    "DEMSensitivityPolicy supports BRANCHWISE, SMOOTH_SURROGATE, "
                    f"or EVENT_AWARE; got {mode.name}."
                )
        values = tuple(
            float(value)
            for value in (
                activation_margin,
                no_tension_margin,
                friction_margin,
                frame_margin,
                cohesion_birth_margin,
                cohesion_rupture_margin,
                rolling_yield_margin,
                torsional_yield_margin,
                acceptance_margin,
                neighborhood_margin,
                perturbation_scale,
            )
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("Sensitivity margins must be finite and positive.")
        (
            self.activation_margin,
            self.no_tension_margin,
            self.friction_margin,
            self.frame_margin,
            self.cohesion_birth_margin,
            self.cohesion_rupture_margin,
            self.rolling_yield_margin,
            self.torsional_yield_margin,
            self.acceptance_margin,
            self.neighborhood_margin,
            self.perturbation_scale,
        ) = values
        self.mode = mode
        self.derivative_contract = branch_policy_contract(
            mode, surfaces=(DerivativeSurface.PHYSICAL_PARAMETER,)
        )
        self.policy_id = canonical_fingerprint(
            {
                "kind": "dem-sensitivity-policy",
                "mode": mode.value,
                "margins": list(values),
            }
        )


class DEMLocalValidityCertificate(StrictModule, NonTrainableState):
    activation_margin: Array
    no_tension_margin: Array
    friction_margin: Array
    frame_margin: Array
    cohesion_birth_margin: Array
    cohesion_rupture_margin: Array
    rolling_yield_margin: Array
    torsional_yield_margin: Array
    acceptance_margin: Array
    neighborhood_margin: Array
    shape_query_margin: Array
    curvature_margin: Array
    contact_capacity_margin: Array
    rejection_reasons: Array
    forward_successful: Array
    locally_valid: Array
    policy_id: str = eqx.field(static=True)
    certificate_id: str = eqx.field(static=True)


class DEMSensitivityResult(StrictModule):
    primal: Any
    sensitivity: Any
    certificate: DEMLocalValidityCertificate
    usable: Array
    derivative_contract: DerivativeContract
    mode: BranchDifferentiationPolicy = eqx.field(static=True)


def dem_local_validity_certificate(
    diagnostics: DEMDiagnostics,
    policy: DEMSensitivityPolicy,
    /,
) -> DEMLocalValidityCertificate:
    if not isinstance(diagnostics, DEMDiagnostics):
        raise TypeError("diagnostics must be DEMDiagnostics.")
    if not isinstance(policy, DEMSensitivityPolicy):
        raise TypeError("policy must be a DEMSensitivityPolicy.")
    margins = (
        diagnostics.minimum_gap_margin,
        diagnostics.minimum_no_tension_margin,
        diagnostics.minimum_friction_switch_margin,
        diagnostics.minimum_frame_transport_margin,
        diagnostics.minimum_cohesion_birth_margin,
        diagnostics.minimum_cohesion_rupture_margin,
        diagnostics.minimum_rolling_yield_margin,
        diagnostics.minimum_torsional_yield_margin,
        diagnostics.acceptance_margin,
        diagnostics.neighborhood_certificate_margin,
        diagnostics.minimum_shape_query_margin,
        diagnostics.minimum_curvature_margin,
        diagnostics.contact_capacity_margin,
    )
    thresholds = (
        policy.activation_margin,
        policy.no_tension_margin,
        policy.friction_margin,
        policy.frame_margin,
        policy.cohesion_birth_margin,
        policy.cohesion_rupture_margin,
        policy.rolling_yield_margin,
        policy.torsional_yield_margin,
        policy.acceptance_margin,
        policy.neighborhood_margin,
        policy.neighborhood_margin,
        0.0,
        0.0,
    )
    valid = diagnostics.successful & (diagnostics.rejection_reasons == 0)
    for margin, threshold in zip(margins, thresholds, strict=True):
        valid = valid & (margin >= threshold)
    return DEMLocalValidityCertificate(
        *margins,
        diagnostics.rejection_reasons,
        diagnostics.successful,
        valid,
        policy.policy_id,
        canonical_fingerprint(
            {
                "kind": "dem-local-validity-certificate",
                "policy": policy.policy_id,
                "schema": "dem-local-validity",
            }
        ),
    )


def _invalid_sensitivity(tree: PyTree[Any], /) -> PyTree[Any]:
    return jax.tree.map(
        lambda leaf: jnp.full_like(leaf, jnp.nan) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _require_branchwise(policy: DEMSensitivityPolicy, owner: str, /) -> None:
    if not isinstance(policy, DEMSensitivityPolicy):
        raise TypeError("policy must be a DEMSensitivityPolicy.")
    match policy.mode:
        case BranchDifferentiationPolicy.BRANCHWISE:
            return
        case _:
            raise ValueError(
                f"{owner} supports only the BRANCHWISE policy; got {policy.mode.name}."
            )


def sharp_branchwise_jvp(
    function: Callable[[PyTree[Any]], PyTree[Any]],
    parameters: PyTree[Any],
    direction: PyTree[Any],
    diagnostics: DEMDiagnostics,
    policy: DEMSensitivityPolicy,
    /,
) -> DEMSensitivityResult:
    _require_branchwise(policy, "sharp_branchwise_jvp")
    primal, tangent = jax.jvp(function, (parameters,), (direction,))
    certificate = dem_local_validity_certificate(diagnostics, policy)
    sensitivity = jax.lax.cond(
        certificate.locally_valid,
        lambda value: value,
        _invalid_sensitivity,
        tangent,
    )
    return DEMSensitivityResult(
        primal,
        sensitivity,
        certificate,
        certificate.locally_valid,
        policy.derivative_contract,
        policy.mode,
    )


def sharp_branchwise_vjp(
    function: Callable[[PyTree[Any]], PyTree[Any]],
    parameters: PyTree[Any],
    cotangent: PyTree[Any],
    diagnostics: DEMDiagnostics,
    policy: DEMSensitivityPolicy,
    /,
) -> DEMSensitivityResult:
    _require_branchwise(policy, "sharp_branchwise_vjp")
    primal, pullback = jax.vjp(function, parameters)
    sensitivity = pullback(cotangent)[0]
    certificate = dem_local_validity_certificate(diagnostics, policy)
    sensitivity = jax.lax.cond(
        certificate.locally_valid,
        lambda value: value,
        _invalid_sensitivity,
        sensitivity,
    )
    return DEMSensitivityResult(
        primal,
        sensitivity,
        certificate,
        certificate.locally_valid,
        policy.derivative_contract,
        policy.mode,
    )


__all__ = [
    "DEMLocalValidityCertificate",
    "DEMSensitivityPolicy",
    "DEMSensitivityResult",
    "DEMTrainableMaterialParameters",
    "dem_local_validity_certificate",
    "sharp_branchwise_jvp",
    "sharp_branchwise_vjp",
]
