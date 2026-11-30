#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from math import isfinite
from numbers import Real
from typing import final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import checked, parse


VolumetricConstraintKind: TypeAlias = Literal["jacobian", "logarithmic"]
type NeoHookeanFormulation = Literal["coupled_log", "decoupled_isochoric"]
_FINITE_STRAIN_SOLVE_PLAN = SmallLinearSolvePlan(3)


def plane_strain_embedding(deformation_gradient: ArrayLike, /) -> Array:
    """Embed a 2-D deformation gradient as ``diag(F, 1)`` in three dimensions."""
    deformation = jnp.asarray(deformation_gradient)
    if deformation.shape[-2:] != (2, 2):
        raise ValueError("Plane-strain deformation gradients must end in 2x2.")
    embedded = jnp.zeros(deformation.shape[:-2] + (3, 3), dtype=deformation.dtype)
    embedded = embedded.at[..., :2, :2].set(deformation)
    return embedded.at[..., 2, 2].set(1.0)


class FiniteStrainKinematics(StrictModule):
    """Pointwise orientation-preserving finite-strain kinematic evidence.

    Two-dimensional inputs are interpreted only as three-dimensional plane strain
    and are stored after the explicit ``diag(F, 1)`` embedding. Three-dimensional
    inputs are unchanged. ``admissible`` requires finite entries, a successful
    native small inverse solve, and a strictly positive Jacobian.
    """

    deformation_gradient: Array
    inverse_deformation_gradient: Array
    jacobian: Array
    cofactor: Array
    right_cauchy_green: Array
    left_cauchy_green: Array
    inverse_condition_estimate: Array
    inverse_residual_norm: Array
    admissible: Array
    dimension: int = eqx.field(static=True)
    kinematics: str = eqx.field(static=True)

    def __init__(self, deformation_gradient: ArrayLike, /) -> None:
        deformation = jnp.asarray(deformation_gradient)
        trailing_shape = deformation.shape[-2:]
        if trailing_shape == (2, 2):
            dimension = 2
            embedded = plane_strain_embedding(deformation)
        elif trailing_shape == (3, 3):
            dimension = 3
            embedded = deformation
        else:
            raise ValueError(
                "Finite-strain deformation gradients must end in 2x2 or 3x3."
            )

        identity = jnp.eye(3, dtype=embedded.dtype)
        inverse = solve_small_linear(
            _FINITE_STRAIN_SOLVE_PLAN,
            embedded,
            jnp.broadcast_to(identity, embedded.shape),
        )
        jacobian = inverse.determinant
        inverse_deformation = inverse.value
        inverse_transpose = jnp.swapaxes(inverse_deformation, -1, -2)
        finite = jnp.all(jnp.isfinite(embedded), axis=(-2, -1))
        admissible = (
            finite & inverse.successful & jnp.isfinite(jacobian) & (jacobian > 0.0)
        )

        self.deformation_gradient = embedded
        self.inverse_deformation_gradient = inverse_deformation
        self.jacobian = jacobian
        self.cofactor = jacobian[..., None, None] * inverse_transpose
        self.right_cauchy_green = ein.contract("...ki,...kj->...ij", embedded, embedded)
        self.left_cauchy_green = ein.contract("...ik,...jk->...ij", embedded, embedded)
        self.inverse_condition_estimate = inverse.condition_estimate
        self.inverse_residual_norm = inverse.residual_norm
        self.admissible = admissible
        self.dimension = dimension
        self.kinematics = "plane_strain" if dimension == 2 else "three_dimensional"

    @property
    def determinant(self) -> Array:
        return self.jacobian

    @property
    def volume_ratio(self) -> Array:
        return self.jacobian

    @property
    def inverse_transpose(self) -> Array:
        return jnp.swapaxes(self.inverse_deformation_gradient, -1, -2)


def finite_strain_kinematics(
    deformation_gradient: FiniteStrainKinematics | ArrayLike, /
) -> FiniteStrainKinematics:
    """Return canonical finite-strain kinematics, preserving prepared evidence."""
    if isinstance(deformation_gradient, FiniteStrainKinematics):
        return deformation_gradient
    return FiniteStrainKinematics(deformation_gradient)


class VolumetricConstraint(StrictModule, NonTrainableState):
    """Immutable incompressibility constraint in Jacobian or logarithmic form.

    ``kind="jacobian"`` evaluates ``J - 1`` with derivative ``cof(F)``.
    ``kind="logarithmic"`` evaluates ``log(J)`` with derivative ``F^{-T}``.
    Values and derivatives are non-finite outside the orientation-preserving
    admissible set.
    """

    kind: VolumetricConstraintKind = eqx.field(static=True)

    def __init__(self, kind: VolumetricConstraintKind = "jacobian", /) -> None:
        self.kind = parse(kind, VolumetricConstraintKind, "kind")

    def value(self, deformation_gradient: FiniteStrainKinematics | ArrayLike, /) -> Array:
        kinematics = finite_strain_kinematics(deformation_gradient)
        if self.kind == "jacobian":
            value = kinematics.jacobian - 1.0
        else:
            value = jnp.log(jnp.where(kinematics.admissible, kinematics.jacobian, 1.0))
        return jnp.where(kinematics.admissible, value, jnp.nan)

    def derivative(
        self, deformation_gradient: FiniteStrainKinematics | ArrayLike, /
    ) -> Array:
        kinematics = finite_strain_kinematics(deformation_gradient)
        derivative = (
            kinematics.cofactor
            if self.kind == "jacobian"
            else kinematics.inverse_transpose
        )
        return jnp.where(
            kinematics.admissible[..., None, None],
            derivative,
            jnp.full_like(derivative, jnp.nan),
        )

    def evaluate(
        self, deformation_gradient: FiniteStrainKinematics | ArrayLike, /
    ) -> tuple[Array, Array]:
        """Evaluate the scalar constraint and its derivative with respect to ``F``."""
        kinematics = finite_strain_kinematics(deformation_gradient)
        return self.value(kinematics), self.derivative(kinematics)


def volumetric_constraint(
    deformation_gradient: FiniteStrainKinematics | ArrayLike, /
) -> Array:
    """Evaluate the orientation-preserving incompressibility residual ``J - 1``."""
    return VolumetricConstraint("jacobian").value(deformation_gradient)


def logarithmic_volumetric_constraint(
    deformation_gradient: FiniteStrainKinematics | ArrayLike, /
) -> Array:
    """Evaluate the orientation-preserving incompressibility residual ``log(J)``."""
    return VolumetricConstraint("logarithmic").value(deformation_gradient)


def _embedded_area_vector(
    vector: ArrayLike, kinematics: FiniteStrainKinematics, /
) -> tuple[Array, int]:
    area_vector = jnp.asarray(vector)
    if area_vector.shape[-1:] == (3,):
        return area_vector, 3
    if kinematics.dimension == 2 and area_vector.shape[-1:] == (2,):
        embedded = jnp.zeros(area_vector.shape[:-1] + (3,), dtype=area_vector.dtype)
        return embedded.at[..., :2].set(area_vector), 2
    raise ValueError(
        "Nanson area vectors must have three components, or two for plane strain."
    )


def _restore_area_vector(vector: Array, dimension: int, /) -> Array:
    return vector if dimension == 3 else vector[..., :2]


def nanson_transform(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_area_vector: ArrayLike,
    /,
) -> Array:
    r"""Push an oriented reference-area vector into the current frame.

    This is Nanson's formula ``n da = J F^{-T} N dA``. Inputs and outputs are
    signed, oriented area vectors rather than unit normals; no normal sign is
    selected or changed. The map is reference-to-current and is non-finite when
    ``F`` is not orientation preserving.
    """
    kinematics = finite_strain_kinematics(deformation_gradient)
    reference, dimension = _embedded_area_vector(reference_area_vector, kinematics)
    current = ein.contract("...ij,...j->...i", kinematics.cofactor, reference)
    current = jnp.where(
        kinematics.admissible[..., None], current, jnp.full_like(current, jnp.nan)
    )
    return _restore_area_vector(current, dimension)


def inverse_nanson_transform(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    current_area_vector: ArrayLike,
    /,
) -> Array:
    r"""Pull an oriented current-area vector back to the reference frame.

    This is the inverse of Nanson's orientation-preserving map,
    ``N dA = J^{-1} F^T n da``. It preserves the caller's oriented-vector sign
    and performs a current-to-reference frame transformation.
    """
    kinematics = finite_strain_kinematics(deformation_gradient)
    current, dimension = _embedded_area_vector(current_area_vector, kinematics)
    reference = (
        ein.contract("...ji,...j->...i", kinematics.deformation_gradient, current)
        / jnp.where(kinematics.admissible, kinematics.jacobian, 1.0)[..., None]
    )
    reference = jnp.where(
        kinematics.admissible[..., None],
        reference,
        jnp.full_like(reference, jnp.nan),
    )
    return _restore_area_vector(reference, dimension)


class NansonResponse(StrictModule):
    """Reference-to-current oriented-area evidence with explicit frame fields."""

    reference_area_vector: Array
    current_area_vector: Array
    area_ratio: Array
    admissible: Array


def nanson_response(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_area_vector: ArrayLike,
    /,
) -> NansonResponse:
    """Evaluate Nanson's signed reference-to-current map and area-scale evidence."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    reference = jnp.asarray(reference_area_vector)
    current = nanson_transform(kinematics, reference)
    reference_norm = jnp.sqrt(jnp.sum(reference * reference, axis=-1))
    current_norm = jnp.sqrt(jnp.sum(current * current, axis=-1))
    valid_vector = (
        jnp.all(jnp.isfinite(reference), axis=-1)
        & jnp.isfinite(reference_norm)
        & (reference_norm > 0.0)
    )
    admissible = kinematics.admissible & valid_vector & jnp.isfinite(current_norm)
    area_ratio = current_norm / jnp.where(valid_vector, reference_norm, 1.0)
    area_ratio = jnp.where(admissible, area_ratio, jnp.nan)
    return NansonResponse(reference, current, area_ratio, admissible)


def first_piola_to_cauchy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    first_piola: ArrayLike,
    /,
) -> Array:
    r"""Push reference-frame first Piola stress to current-frame Cauchy stress.

    The orientation-preserving Nanson relation is ``sigma = J^{-1} P F^T``.
    ``P`` is a reference-to-current two-point tensor and ``sigma`` acts in the
    current frame. No traction or normal sign convention is silently reversed.
    """
    kinematics = finite_strain_kinematics(deformation_gradient)
    stress = jnp.asarray(first_piola)
    if stress.shape[-2:] != (3, 3):
        raise ValueError("First Piola stress must end in 3x3 in the embedded frame.")
    cauchy = (
        ein.contract("...ij,...kj->...ik", stress, kinematics.deformation_gradient)
        / jnp.where(kinematics.admissible, kinematics.jacobian, 1.0)[..., None, None]
    )
    return jnp.where(
        kinematics.admissible[..., None, None],
        cauchy,
        jnp.full_like(cauchy, jnp.nan),
    )


def cauchy_to_first_piola(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    cauchy_stress: ArrayLike,
    /,
) -> Array:
    r"""Pull current-frame Cauchy stress to reference-frame first Piola stress.

    The orientation-preserving inverse Nanson relation is
    ``P = J sigma F^{-T}``; it preserves the traction/normal sign convention.
    """
    kinematics = finite_strain_kinematics(deformation_gradient)
    stress = jnp.asarray(cauchy_stress)
    if stress.shape[-2:] != (3, 3):
        raise ValueError("Cauchy stress must end in 3x3 in the embedded frame.")
    first_piola = kinematics.jacobian[..., None, None] * ein.contract(
        "...ij,...jk->...ik", stress, kinematics.inverse_transpose
    )
    return jnp.where(
        kinematics.admissible[..., None, None],
        first_piola,
        jnp.full_like(first_piola, jnp.nan),
    )


class HyperelasticResponse(StrictModule):
    """Reference-energy/stress/tangent response with numerical admissibility evidence."""

    kinematics: FiniteStrainKinematics
    reference_energy_density: Array
    first_piola: Array
    cauchy_stress: Array
    tangent: Array
    kinematic_admissible: Array
    material_admissible: Array
    admissible: Array

    @property
    def material_tangent(self) -> Array:
        return self.tangent


class HyperelasticLaw(StrictModule):
    """Abstract pure pointwise hyperelastic constitutive law."""

    __strict_abstract__ = True

    @abc.abstractmethod
    def evaluate(self, deformation_gradient: ArrayLike, /) -> HyperelasticResponse:
        raise NotImplementedError


class NeoHookeanParameters(StrictModule, NonTrainableState):
    """Logarithmic compressible Neo-Hookean Lamé parameters."""

    shear_modulus: Array
    lame_lambda: Array

    def __init__(self, shear_modulus: ArrayLike, lame_lambda: ArrayLike, /) -> None:
        shear = jnp.asarray(shear_modulus)
        lambda_ = jnp.asarray(lame_lambda)
        bulk = lambda_ + (2.0 / 3.0) * shear
        if (
            shear.shape != ()
            or lambda_.shape != ()
            or not bool(jnp.isfinite(shear))
            or not bool(jnp.isfinite(lambda_))
            or bool(shear <= 0.0)
            or bool(bulk <= 0.0)
        ):
            raise ValueError(
                "Neo-Hookean shear modulus and implied bulk modulus must be positive finite scalars."
            )
        self.shear_modulus = shear
        self.lame_lambda = lambda_

    @classmethod
    def from_shear_bulk(
        cls,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        /,
    ) -> "NeoHookeanParameters":
        shear = jnp.asarray(shear_modulus)
        bulk = jnp.asarray(bulk_modulus)
        if (
            shear.shape != ()
            or bulk.shape != ()
            or not bool(jnp.isfinite(shear))
            or not bool(jnp.isfinite(bulk))
            or bool(shear <= 0.0)
            or bool(bulk <= 0.0)
        ):
            raise ValueError(
                "Neo-Hookean shear and bulk moduli must be positive finite scalars."
            )
        return cls(shear, bulk - (2.0 / 3.0) * shear)

    @property
    def bulk_modulus(self) -> Array:
        return self.lame_lambda + (2.0 / 3.0) * self.shear_modulus


def _neo_hookean_material_values(
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
    *,
    batch_shape: tuple[int, ...],
) -> tuple[Array, Array, Array]:
    shear = jnp.asarray(shear_modulus)
    lambda_ = jnp.asarray(lame_lambda)
    if jnp.iscomplexobj(shear) or jnp.iscomplexobj(lambda_):
        raise TypeError("Neo-Hookean material values must be real.")
    broadcast_shape = jnp.broadcast_shapes(
        shear.shape,
        lambda_.shape,
        batch_shape,
    )
    if broadcast_shape != batch_shape:
        raise ValueError(
            "Neo-Hookean material values must be scalar fields on the deformation batch."
        )
    shear = jnp.broadcast_to(shear, batch_shape)
    lambda_ = jnp.broadcast_to(lambda_, batch_shape)
    bulk = lambda_ + (2.0 / 3.0) * shear
    admissible = (
        jnp.isfinite(shear) & jnp.isfinite(lambda_) & (shear > 0.0) & (bulk > 0.0)
    )
    return shear, lambda_, admissible


def _neo_hookean_state(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> tuple[FiniteStrainKinematics, Array, Array, Array, Array]:
    kinematics = finite_strain_kinematics(deformation_gradient)
    shear, lambda_, material_admissible = _neo_hookean_material_values(
        shear_modulus,
        lame_lambda,
        batch_shape=kinematics.jacobian.shape,
    )
    admissible = kinematics.admissible & material_admissible
    logarithm = jnp.log(jnp.where(admissible, kinematics.jacobian, 1.0))
    return kinematics, shear, lambda_, material_admissible, logarithm


def neo_hookean_reference_energy_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> Array:
    """Evaluate the canonical reference-volume Neo-Hookean energy kernel."""
    kinematics, shear, lambda_, material_admissible, logarithm = _neo_hookean_state(
        deformation_gradient, shear_modulus, lame_lambda
    )
    first_invariant = ein.contract(
        "...ij,...ij->...",
        kinematics.deformation_gradient,
        kinematics.deformation_gradient,
    )
    energy = (
        0.5 * shear * (first_invariant - 3.0)
        - shear * logarithm
        + 0.5 * lambda_ * logarithm * logarithm
    )
    admissible = kinematics.admissible & material_admissible
    return jnp.where(admissible, energy, jnp.nan)


def neo_hookean_first_piola_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> Array:
    """Evaluate the canonical embedded-frame Neo-Hookean first Piola kernel."""
    kinematics, shear, lambda_, material_admissible, logarithm = _neo_hookean_state(
        deformation_gradient, shear_modulus, lame_lambda
    )
    inverse_transpose = kinematics.inverse_transpose
    stress = (
        shear[..., None, None] * (kinematics.deformation_gradient - inverse_transpose)
        + (lambda_ * logarithm)[..., None, None] * inverse_transpose
    )
    admissible = kinematics.admissible & material_admissible
    return jnp.where(admissible[..., None, None], stress, jnp.full_like(stress, jnp.nan))


def neo_hookean_cauchy_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> Array:
    """Evaluate Cauchy stress through the canonical Nanson stress transform."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    first_piola = neo_hookean_first_piola_from_moduli(
        kinematics, shear_modulus, lame_lambda
    )
    return first_piola_to_cauchy(kinematics, first_piola)


def neo_hookean_tangent_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> Array:
    r"""Evaluate ``dP_iJ/dF_kL`` for the canonical first Piola kernel."""
    kinematics, shear, lambda_, material_admissible, logarithm = _neo_hookean_state(
        deformation_gradient, shear_modulus, lame_lambda
    )
    inverse_transpose = kinematics.inverse_transpose
    identity = jnp.eye(3, dtype=kinematics.deformation_gradient.dtype)
    direct = shear[..., None, None, None, None] * jnp.broadcast_to(
        ein.contract("ik,jl->ijkl", identity, identity),
        shear.shape + (3, 3, 3, 3),
    )
    volumetric = lambda_[..., None, None, None, None] * ein.contract(
        "...ij,...kl->...ijkl",
        inverse_transpose,
        inverse_transpose,
    )
    geometric = (shear - lambda_ * logarithm)[..., None, None, None, None] * ein.contract(
        "...il,...kj->...ijkl",
        inverse_transpose,
        inverse_transpose,
    )
    tangent = direct + volumetric + geometric
    admissible = kinematics.admissible & material_admissible
    return jnp.where(
        admissible[..., None, None, None, None],
        tangent,
        jnp.full_like(tangent, jnp.nan),
    )


def neo_hookean_response_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    /,
) -> HyperelasticResponse:
    """Evaluate all canonical Neo-Hookean observables from scalar Lamé moduli."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    _, _, material_admissible = _neo_hookean_material_values(
        shear_modulus,
        lame_lambda,
        batch_shape=kinematics.jacobian.shape,
    )
    energy = neo_hookean_reference_energy_from_moduli(
        kinematics, shear_modulus, lame_lambda
    )
    first_piola = neo_hookean_first_piola_from_moduli(
        kinematics, shear_modulus, lame_lambda
    )
    cauchy = first_piola_to_cauchy(kinematics, first_piola)
    tangent = neo_hookean_tangent_from_moduli(kinematics, shear_modulus, lame_lambda)
    admissible = kinematics.admissible & material_admissible
    return HyperelasticResponse(
        kinematics,
        energy,
        first_piola,
        cauchy,
        tangent,
        kinematics.admissible,
        material_admissible,
        admissible,
    )


def neo_hookean_reference_energy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return neo_hookean_reference_energy_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.lame_lambda
    )


def neo_hookean_first_piola(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return neo_hookean_first_piola_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.lame_lambda
    )


def neo_hookean_cauchy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return neo_hookean_cauchy_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.lame_lambda
    )


def neo_hookean_tangent(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return neo_hookean_tangent_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.lame_lambda
    )


def neo_hookean_response(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> HyperelasticResponse:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return neo_hookean_response_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.lame_lambda
    )


class NeoHookeanLaw(HyperelasticLaw, NonTrainableState):
    """Canonical logarithmic compressible Neo-Hookean constitutive law."""

    parameters: NeoHookeanParameters

    @checked
    def __init__(self, parameters: NeoHookeanParameters, /) -> None:
        self.parameters = parameters

    def evaluate(self, deformation_gradient: ArrayLike, /) -> HyperelasticResponse:
        return neo_hookean_response(deformation_gradient, self.parameters)


def _real_finite_strain_kinematics(
    deformation_gradient: FiniteStrainKinematics | ArrayLike, /
) -> FiniteStrainKinematics:
    if isinstance(deformation_gradient, FiniteStrainKinematics):
        if jnp.iscomplexobj(deformation_gradient.deformation_gradient):
            raise TypeError("Decoupled Neo-Hookean deformation gradients must be real.")
        return deformation_gradient
    array = jnp.asarray(deformation_gradient)
    if jnp.iscomplexobj(array):
        raise TypeError("Decoupled Neo-Hookean deformation gradients must be real.")
    return finite_strain_kinematics(array)


def _as_real_decoupled_modulus(value: ArrayLike, /) -> Array:
    if isinstance(value, bool):
        raise TypeError("Decoupled Neo-Hookean material values must be real.")
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array) or not (
        jnp.issubdtype(array.dtype, jnp.floating)
        or jnp.issubdtype(array.dtype, jnp.integer)
    ):
        raise TypeError("Decoupled Neo-Hookean material values must be real.")
    return array


def _decoupled_neo_hookean_material_values(
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
    *,
    batch_shape: tuple[int, ...],
) -> tuple[Array, Array, Array]:
    shear = _as_real_decoupled_modulus(shear_modulus)
    bulk = _as_real_decoupled_modulus(bulk_modulus)
    broadcast_shape = jnp.broadcast_shapes(
        shear.shape,
        bulk.shape,
        batch_shape,
    )
    if broadcast_shape != batch_shape:
        raise ValueError(
            "Decoupled Neo-Hookean material values must be scalar fields on the deformation batch."
        )
    shear = jnp.broadcast_to(shear, batch_shape)
    bulk = jnp.broadcast_to(bulk, batch_shape)
    admissible = jnp.isfinite(shear) & jnp.isfinite(bulk) & (shear > 0.0) & (bulk > 0.0)
    return shear, bulk, admissible


def _decoupled_neo_hookean_state(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> tuple[FiniteStrainKinematics, Array, Array, Array, Array, Array, Array]:
    kinematics = _real_finite_strain_kinematics(deformation_gradient)
    shear, bulk, material_admissible = _decoupled_neo_hookean_material_values(
        shear_modulus,
        bulk_modulus,
        batch_shape=kinematics.jacobian.shape,
    )
    admissible = kinematics.admissible & material_admissible
    safe_jacobian = jnp.where(admissible, kinematics.jacobian, 1.0)
    logarithm = jnp.log(safe_jacobian)
    isochoric_scale = jnp.exp((-2.0 / 3.0) * logarithm)
    first_invariant = ein.contract(
        "...ij,...ij->...",
        kinematics.deformation_gradient,
        kinematics.deformation_gradient,
    )
    return (
        kinematics,
        shear,
        bulk,
        material_admissible,
        logarithm,
        isochoric_scale,
        first_invariant,
    )


def decoupled_neo_hookean_reference_energy_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> Array:
    r"""Evaluate the decoupled isochoric-volumetric Neo-Hookean energy density.

    Computes ``0.5 * mu * (J^(-2/3) * I_1 - 3) + 0.5 * kappa * (ln J)^2``.
    """
    (
        kinematics,
        shear,
        bulk,
        material_admissible,
        logarithm,
        isochoric_scale,
        first_invariant,
    ) = _decoupled_neo_hookean_state(deformation_gradient, shear_modulus, bulk_modulus)
    energy = (
        0.5 * shear * (isochoric_scale * first_invariant - 3.0)
        + 0.5 * bulk * logarithm * logarithm
    )
    admissible = kinematics.admissible & material_admissible
    return jnp.where(admissible, energy, jnp.nan)


def decoupled_neo_hookean_first_piola_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> Array:
    r"""Evaluate the decoupled isochoric-volumetric Neo-Hookean first Piola stress."""
    (
        kinematics,
        shear,
        bulk,
        material_admissible,
        logarithm,
        isochoric_scale,
        first_invariant,
    ) = _decoupled_neo_hookean_state(deformation_gradient, shear_modulus, bulk_modulus)
    inverse_transpose = kinematics.inverse_transpose
    isochoric_factor = (shear * isochoric_scale)[..., None, None]
    stress = (
        isochoric_factor
        * (
            kinematics.deformation_gradient
            - ((1.0 / 3.0) * first_invariant)[..., None, None] * inverse_transpose
        )
        + (bulk * logarithm)[..., None, None] * inverse_transpose
    )
    admissible = kinematics.admissible & material_admissible
    return jnp.where(
        admissible[..., None, None],
        stress,
        jnp.full_like(stress, jnp.nan),
    )


def decoupled_neo_hookean_cauchy_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> Array:
    r"""Evaluate the decoupled isochoric-volumetric Neo-Hookean Cauchy stress."""
    (
        kinematics,
        shear,
        bulk,
        material_admissible,
        logarithm,
        isochoric_scale,
        first_invariant,
    ) = _decoupled_neo_hookean_state(deformation_gradient, shear_modulus, bulk_modulus)
    admissible = kinematics.admissible & material_admissible
    safe_jacobian = jnp.where(admissible, kinematics.jacobian, 1.0)
    identity = jnp.broadcast_to(
        jnp.eye(3, dtype=kinematics.deformation_gradient.dtype),
        kinematics.deformation_gradient.shape,
    )
    deviatoric_b = (
        kinematics.left_cauchy_green
        - ((1.0 / 3.0) * first_invariant)[..., None, None] * identity
    )
    cauchy = (shear * isochoric_scale / safe_jacobian)[..., None, None] * deviatoric_b + (
        bulk * logarithm / safe_jacobian
    )[..., None, None] * identity
    return jnp.where(
        admissible[..., None, None],
        cauchy,
        jnp.full_like(cauchy, jnp.nan),
    )


def decoupled_neo_hookean_tangent_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> Array:
    r"""Evaluate ``dP_iJ/dF_kL`` for the decoupled Neo-Hookean first Piola stress."""
    (
        kinematics,
        shear,
        bulk,
        material_admissible,
        logarithm,
        isochoric_scale,
        first_invariant,
    ) = _decoupled_neo_hookean_state(deformation_gradient, shear_modulus, bulk_modulus)
    deformation = kinematics.deformation_gradient
    inverse_transpose = kinematics.inverse_transpose
    mu_iso = shear * isochoric_scale
    identity = jnp.eye(3, dtype=deformation.dtype)
    direct = mu_iso[..., None, None, None, None] * jnp.broadcast_to(
        ein.contract("ik,jl->ijkl", identity, identity),
        shear.shape + (3, 3, 3, 3),
    )
    mixed = (-(2.0 / 3.0) * mu_iso)[..., None, None, None, None] * (
        ein.contract("...ij,...kl->...ijkl", deformation, inverse_transpose)
        + ein.contract("...ij,...kl->...ijkl", inverse_transpose, deformation)
    )
    volumetric = ((2.0 / 9.0) * mu_iso * first_invariant + bulk)[
        ..., None, None, None, None
    ] * ein.contract("...ij,...kl->...ijkl", inverse_transpose, inverse_transpose)
    geometric = ((1.0 / 3.0) * mu_iso * first_invariant - bulk * logarithm)[
        ..., None, None, None, None
    ] * ein.contract("...il,...kj->...ijkl", inverse_transpose, inverse_transpose)
    tangent = direct + mixed + volumetric + geometric
    admissible = kinematics.admissible & material_admissible
    return jnp.where(
        admissible[..., None, None, None, None],
        tangent,
        jnp.full_like(tangent, jnp.nan),
    )


def decoupled_neo_hookean_response_from_moduli(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    shear_modulus: ArrayLike,
    bulk_modulus: ArrayLike,
    /,
) -> HyperelasticResponse:
    """Evaluate all decoupled Neo-Hookean observables from shear and bulk moduli."""
    kinematics = _real_finite_strain_kinematics(deformation_gradient)
    _, _, material_admissible = _decoupled_neo_hookean_material_values(
        shear_modulus,
        bulk_modulus,
        batch_shape=kinematics.jacobian.shape,
    )
    energy = decoupled_neo_hookean_reference_energy_from_moduli(
        kinematics, shear_modulus, bulk_modulus
    )
    first_piola = decoupled_neo_hookean_first_piola_from_moduli(
        kinematics, shear_modulus, bulk_modulus
    )
    cauchy = decoupled_neo_hookean_cauchy_from_moduli(
        kinematics, shear_modulus, bulk_modulus
    )
    tangent = decoupled_neo_hookean_tangent_from_moduli(
        kinematics, shear_modulus, bulk_modulus
    )
    admissible = kinematics.admissible & material_admissible
    return HyperelasticResponse(
        kinematics,
        energy,
        first_piola,
        cauchy,
        tangent,
        kinematics.admissible,
        material_admissible,
        admissible,
    )


def decoupled_neo_hookean_reference_energy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return decoupled_neo_hookean_reference_energy_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.bulk_modulus
    )


def decoupled_neo_hookean_first_piola(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return decoupled_neo_hookean_first_piola_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.bulk_modulus
    )


def decoupled_neo_hookean_cauchy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return decoupled_neo_hookean_cauchy_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.bulk_modulus
    )


def decoupled_neo_hookean_tangent(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> Array:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return decoupled_neo_hookean_tangent_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.bulk_modulus
    )


def decoupled_neo_hookean_response(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    parameters: NeoHookeanParameters,
    /,
) -> HyperelasticResponse:
    if not isinstance(parameters, NeoHookeanParameters):
        raise TypeError("parameters must be NeoHookeanParameters.")
    return decoupled_neo_hookean_response_from_moduli(
        deformation_gradient, parameters.shear_modulus, parameters.bulk_modulus
    )


@final
class DecoupledNeoHookeanLaw(HyperelasticLaw, NonTrainableState):
    """Decoupled isochoric-volumetric compressible Neo-Hookean constitutive law."""

    parameters: NeoHookeanParameters

    @checked
    def __init__(self, parameters: NeoHookeanParameters, /) -> None:
        self.parameters = parameters

    def evaluate(self, deformation_gradient: ArrayLike, /) -> HyperelasticResponse:
        return decoupled_neo_hookean_response(deformation_gradient, self.parameters)


def _validate_displacement_gradient(displacement_gradient: ArrayLike, /) -> Array:
    gradient = jnp.asarray(displacement_gradient)
    if jnp.iscomplexobj(gradient) or not jnp.issubdtype(gradient.dtype, jnp.floating):
        raise TypeError("Displacement gradients must be real floating-point arrays.")
    if gradient.ndim < 2 or gradient.shape[-2:] not in ((2, 2), (3, 3)):
        raise ValueError("Displacement gradients must end in 2x2 or 3x3.")
    return gradient


def green_lagrange_strain_from_displacement_gradient(
    displacement_gradient: ArrayLike, /
) -> Array:
    r"""Evaluate ``E = 0.5 * (H + H^T + H^T H)`` directly from ``H = grad_u``.

    Computing Green-Lagrange strain directly from the displacement gradient
    eliminates catastrophic ``F = I + H`` and ``F^T F - I`` cancellation in
    single precision at small strains.
    """
    gradient = _validate_displacement_gradient(displacement_gradient)
    quadratic = ein.contract("...ki,...kj->...ij", gradient, gradient)
    return 0.5 * (gradient + jnp.swapaxes(gradient, -1, -2) + quadratic)


@final
class SmallStrainPrecisionEvidence(StrictModule, NonTrainableState):
    """Pure-JAX small-strain cancellation diagnostic for ``F = I + grad_u``."""

    dtype_name: str = eqx.field(static=True)
    machine_epsilon: float = eqx.field(static=True)
    max_displacement_gradient_norm: Array
    min_nonzero_gradient_norm: Array
    estimated_cancellation_digits: Array
    estimated_relative_strain_error: Array
    condition_amplified_floor: Array
    cancellation_risk: Array
    evidence_id: str = eqx.field(static=True)


def _validate_condition_estimate(
    condition_estimate: ArrayLike,
    metric_dtype: DTypeLike,
    /,
) -> Array:
    if isinstance(condition_estimate, bool):
        raise TypeError("condition_estimate must be a real scalar.")
    cond_raw = jnp.asarray(condition_estimate)
    if jnp.iscomplexobj(cond_raw) or not (
        jnp.issubdtype(cond_raw.dtype, jnp.floating)
        or jnp.issubdtype(cond_raw.dtype, jnp.integer)
    ):
        raise TypeError("condition_estimate must be a real scalar.")
    if cond_raw.ndim != 0:
        raise ValueError("condition_estimate must be a scalar.")
    raw_one = jnp.asarray(
        1.0 if jnp.issubdtype(cond_raw.dtype, jnp.floating) else 1,
        dtype=cond_raw.dtype,
    )
    one = jnp.asarray(1.0, dtype=metric_dtype)
    cond = cond_raw.astype(metric_dtype)
    invalid = (
        (~jnp.isfinite(cond_raw))
        | (cond_raw < raw_one)
        | (~jnp.isfinite(cond))
        | (cond < one)
    )
    return eqx.error_if(
        cond,
        invalid,
        "condition_estimate must be finite and at least 1.0.",
    )


def diagnose_small_strain_precision(
    displacement_gradient: ArrayLike,
    /,
    *,
    condition_estimate: ArrayLike = 1.0,
    tolerance: float = 1e-4,
) -> SmallStrainPrecisionEvidence:
    """Diagnose catastrophic small-strain cancellation in ``F = I + grad_u``."""
    gradient = _validate_displacement_gradient(displacement_gradient)
    if gradient.size == 0:
        raise ValueError("Displacement gradients must be non-empty.")
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise TypeError("tolerance must be a real number.")
    tol_scalar = float(tolerance)
    if not isfinite(tol_scalar) or tol_scalar <= 0.0:
        raise ValueError("tolerance must be finite and positive.")

    dtype_name = str(gradient.dtype.name)
    eps_scalar = float(jnp.finfo(gradient.dtype).eps)
    metric_dtype = jnp.float64 if gradient.dtype == jnp.float64 else jnp.float32
    cond = _validate_condition_estimate(condition_estimate, metric_dtype)
    work = gradient.astype(metric_dtype)
    eps = jnp.asarray(eps_scalar, dtype=metric_dtype)
    tol = jnp.asarray(tol_scalar, dtype=metric_dtype)
    one = jnp.asarray(1.0, dtype=metric_dtype)
    zero = jnp.asarray(0.0, dtype=metric_dtype)
    inf = jnp.asarray(jnp.inf, dtype=metric_dtype)

    point_norms = jnp.sqrt(jnp.sum(work * work, axis=(-2, -1)))
    max_norm = jnp.max(point_norms)
    nonzero = point_norms > zero
    min_nonzero = jnp.where(
        jnp.any(nonzero),
        jnp.min(jnp.where(nonzero, point_norms, inf)),
        zero,
    )
    safe_norm = jnp.maximum(max_norm, eps)
    cancellation_digits = jnp.log10(one + one / safe_norm)
    relative_strain_error = eps / safe_norm
    condition_floor = cond * eps
    effective_tol = jnp.maximum(tol, eps)
    cancellation_risk = (
        (relative_strain_error > tol)
        | (max_norm < condition_floor / effective_tol)
        | (~jnp.isfinite(max_norm))
        | (~jnp.isfinite(cond))
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "small-strain-precision-evidence",
            "dtype_name": dtype_name,
            "machine_epsilon": eps_scalar,
            "shape": list(gradient.shape),
            "tolerance": tol_scalar,
        }
    )
    return SmallStrainPrecisionEvidence(
        dtype_name=dtype_name,
        machine_epsilon=eps_scalar,
        max_displacement_gradient_norm=max_norm,
        min_nonzero_gradient_norm=min_nonzero,
        estimated_cancellation_digits=cancellation_digits,
        estimated_relative_strain_error=relative_strain_error,
        condition_amplified_floor=condition_floor,
        cancellation_risk=cancellation_risk,
        evidence_id=evidence_id,
    )


__all__ = [
    "DecoupledNeoHookeanLaw",
    "FiniteStrainKinematics",
    "HyperelasticLaw",
    "HyperelasticResponse",
    "NansonResponse",
    "NeoHookeanFormulation",
    "NeoHookeanLaw",
    "NeoHookeanParameters",
    "SmallStrainPrecisionEvidence",
    "VolumetricConstraint",
    "VolumetricConstraintKind",
    "cauchy_to_first_piola",
    "decoupled_neo_hookean_cauchy",
    "decoupled_neo_hookean_cauchy_from_moduli",
    "decoupled_neo_hookean_first_piola",
    "decoupled_neo_hookean_first_piola_from_moduli",
    "decoupled_neo_hookean_reference_energy",
    "decoupled_neo_hookean_reference_energy_from_moduli",
    "decoupled_neo_hookean_response",
    "decoupled_neo_hookean_response_from_moduli",
    "decoupled_neo_hookean_tangent",
    "decoupled_neo_hookean_tangent_from_moduli",
    "diagnose_small_strain_precision",
    "finite_strain_kinematics",
    "first_piola_to_cauchy",
    "green_lagrange_strain_from_displacement_gradient",
    "inverse_nanson_transform",
    "logarithmic_volumetric_constraint",
    "nanson_response",
    "nanson_transform",
    "neo_hookean_cauchy",
    "neo_hookean_cauchy_from_moduli",
    "neo_hookean_first_piola",
    "neo_hookean_first_piola_from_moduli",
    "neo_hookean_reference_energy",
    "neo_hookean_reference_energy_from_moduli",
    "neo_hookean_response",
    "neo_hookean_response_from_moduli",
    "neo_hookean_tangent",
    "neo_hookean_tangent_from_moduli",
    "plane_strain_embedding",
    "volumetric_constraint",
]
