#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hard-Magnetic Soft Elastomer (HMSE, Zhao et al. 2019) continuum mechanics."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import final, Literal, TypeIs

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...electromagnetics._magnetostatics_core import (
    _as_real_float_actuation,
    AbstractMagneticFieldProvider,
    MagneticActuationState,
)
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    finite_element_form_from_functional,
    FiniteElementForm,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...operators.mechanics import (
    finite_strain_kinematics,
    FiniteStrainKinematics,
    first_piola_to_cauchy,
    HyperelasticLaw,
    HyperelasticResponse,
    neo_hookean_reference_energy,
    neo_hookean_response,
    NeoHookeanParameters,
)
from ...typing import checked, ConvertibleToArray, Float, Identifier
from ...variational import (
    FieldJetSpec,
    Functional,
    FunctionalContext,
    LocalFieldJet,
    LocalGeometry,
    LocalIntegralTerm,
)


_PRECISION = jax.lax.Precision.HIGHEST
_VEC3_DIM: int = 3

type HMSEMPMBaseParameters = (
    StrictModule
    | ConvertibleToArray
    | Mapping[str, HMSEMPMBaseParameters]
    | Sequence[HMSEMPMBaseParameters]
    | None
)
type HMSEMPMExternalArguments = (
    ConvertibleToArray | Mapping[str, MagneticActuationState] | None
)


def _as_real_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be a real numeric array, got {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        return arr.astype(jnp.float64)
    return arr


def _normalize_vec3(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float(value, name)
    if arr.shape != (_VEC3_DIM,):
        raise ValueError(f"{name} must have shape (3,); got {arr.shape}.")
    return arr


def _normalize_scalar(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float(value, name)
    if arr.shape != ():
        raise ValueError(f"{name} must be scalar; got shape {arr.shape}.")
    return arr


def _broadcast_vec3(
    value: ConvertibleToArray,
    batch_shape: tuple[int, ...],
    dtype: jnp.dtype,
    name: str,
    /,
) -> Array:
    arr = _as_real_float(value, name).astype(dtype)
    if arr.ndim < 1 or arr.shape[-1] != _VEC3_DIM:
        raise ValueError(f"{name} must have trailing shape (3,); got {arr.shape}.")
    leading = arr.shape[:-1]
    if jnp.broadcast_shapes(leading, batch_shape) != batch_shape:
        raise ValueError(
            f"{name} leading shape {leading} cannot broadcast to {batch_shape}."
        )
    return jnp.broadcast_to(arr, batch_shape + (_VEC3_DIM,))


def _broadcast_scalar_field(
    value: ConvertibleToArray,
    batch_shape: tuple[int, ...],
    dtype: jnp.dtype,
    name: str,
    /,
) -> Array:
    arr = _as_real_float(value, name).astype(dtype)
    if jnp.broadcast_shapes(arr.shape, batch_shape) != batch_shape:
        raise ValueError(f"{name} shape {arr.shape} cannot broadcast to {batch_shape}.")
    return jnp.broadcast_to(arr, batch_shape)


def _embed_3d(deformation: Array, /) -> Array:
    trailing = deformation.shape[-2:]
    if trailing == (3, 3):
        return deformation
    if trailing == (2, 2):
        embedded = jnp.zeros(deformation.shape[:-2] + (3, 3), dtype=deformation.dtype)
        embedded = embedded.at[..., :2, :2].set(deformation)
        return embedded.at[..., 2, 2].set(jnp.asarray(1.0, dtype=deformation.dtype))
    raise ValueError(
        f"Deformation gradients must end in (2, 2) or (3, 3); got {deformation.shape}."
    )


def hmse_magnetic_reference_energy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_magnetization_a_per_m: ConvertibleToArray,
    magnetic_field_t: ConvertibleToArray,
    /,
) -> Array:
    r"""Evaluate ideal HMSE magnetic reference free energy ``Psi_mag = -(F M_0) . B``."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    m0_raw = _as_real_float(
        reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
    )
    b_raw = _as_real_float(magnetic_field_t, "magnetic_field_t")
    dtype = jnp.result_type(
        kinematics.deformation_gradient.dtype, m0_raw.dtype, b_raw.dtype
    )
    batch_shape = kinematics.jacobian.shape
    f_mat = kinematics.deformation_gradient.astype(dtype)
    m0 = _broadcast_vec3(m0_raw, batch_shape, dtype, "reference_magnetization_a_per_m")
    b_vec = _broadcast_vec3(b_raw, batch_shape, dtype, "magnetic_field_t")
    fm0 = ein.contract(
        "...ij,...j->...i", f_mat, m0, use_blas=False, precision=_PRECISION
    )
    energy = -jnp.sum(fm0 * b_vec, axis=-1)
    admissible = (
        kinematics.admissible
        & jnp.all(jnp.isfinite(m0), axis=-1)
        & jnp.all(jnp.isfinite(b_vec), axis=-1)
    )
    return jnp.where(admissible, energy, jnp.asarray(jnp.nan, dtype=dtype))


def hmse_magnetic_first_piola(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_magnetization_a_per_m: ConvertibleToArray,
    magnetic_field_t: ConvertibleToArray,
    /,
) -> Array:
    r"""Evaluate exact HMSE magnetic First Piola-Kirchhoff stress ``P_mag = -B (x) M_0``."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    m0_raw = _as_real_float(
        reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
    )
    b_raw = _as_real_float(magnetic_field_t, "magnetic_field_t")
    dtype = jnp.result_type(
        kinematics.deformation_gradient.dtype, m0_raw.dtype, b_raw.dtype
    )
    batch_shape = kinematics.jacobian.shape
    m0 = _broadcast_vec3(m0_raw, batch_shape, dtype, "reference_magnetization_a_per_m")
    b_vec = _broadcast_vec3(b_raw, batch_shape, dtype, "magnetic_field_t")
    p_mag = -ein.contract(
        "...i,...j->...ij", b_vec, m0, use_blas=False, precision=_PRECISION
    )
    admissible = (
        kinematics.admissible
        & jnp.all(jnp.isfinite(m0), axis=-1)
        & jnp.all(jnp.isfinite(b_vec), axis=-1)
    )
    return jnp.where(admissible[..., None, None], p_mag, jnp.full_like(p_mag, jnp.nan))


def hmse_magnetic_cauchy(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_magnetization_a_per_m: ConvertibleToArray,
    magnetic_field_t: ConvertibleToArray,
    /,
) -> Array:
    r"""Evaluate exact asymmetric HMSE Cauchy stress ``sigma_mag = -J^{-1} B (x) (F M_0)``."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    p_mag = hmse_magnetic_first_piola(
        kinematics, reference_magnetization_a_per_m, magnetic_field_t
    )
    return first_piola_to_cauchy(kinematics, p_mag)


def hmse_magnetic_body_torque(
    deformation_gradient: FiniteStrainKinematics | ArrayLike,
    reference_magnetization_a_per_m: ConvertibleToArray,
    magnetic_field_t: ConvertibleToArray,
    /,
) -> Array:
    r"""Evaluate current-volume magnetic body torque density ``tau_mag = J^{-1} (F M_0) x B``."""
    kinematics = finite_strain_kinematics(deformation_gradient)
    m0_raw = _as_real_float(
        reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
    )
    b_raw = _as_real_float(magnetic_field_t, "magnetic_field_t")
    dtype = jnp.result_type(
        kinematics.deformation_gradient.dtype, m0_raw.dtype, b_raw.dtype
    )
    batch_shape = kinematics.jacobian.shape
    f_mat = kinematics.deformation_gradient.astype(dtype)
    m0 = _broadcast_vec3(m0_raw, batch_shape, dtype, "reference_magnetization_a_per_m")
    b_vec = _broadcast_vec3(b_raw, batch_shape, dtype, "magnetic_field_t")
    fm0 = ein.contract(
        "...ij,...j->...i", f_mat, m0, use_blas=False, precision=_PRECISION
    )
    admissible = (
        kinematics.admissible
        & jnp.all(jnp.isfinite(m0), axis=-1)
        & jnp.all(jnp.isfinite(b_vec), axis=-1)
    )
    safe_j = jnp.where(
        admissible, kinematics.jacobian.astype(dtype), jnp.asarray(1.0, dtype=dtype)
    )
    torque = jnp.cross(fm0, b_vec) / safe_j[..., None]
    return jnp.where(admissible[..., None], torque, jnp.full_like(torque, jnp.nan))


@final
class HMSEParameters(StrictModule, NonTrainableState):
    """Uniform-field Hard-Magnetic Soft Elastomer (Zhao et al. 2019) parameters."""

    __strict_contract__ = True

    elastic: NeoHookeanParameters | HyperelasticLaw
    reference_magnetization_a_per_m: Float[Literal[3]]
    magnetic_field_t: Float[Literal[3]]

    @checked
    def __init__(
        self,
        elastic: NeoHookeanParameters | HyperelasticLaw,
        reference_magnetization_a_per_m: ConvertibleToArray,
        magnetic_field_t: ConvertibleToArray,
        /,
    ) -> None:
        m0 = _normalize_vec3(
            reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
        )
        b_field = _normalize_vec3(magnetic_field_t, "magnetic_field_t")
        dtype = jnp.result_type(m0.dtype, b_field.dtype)
        m0 = m0.astype(dtype)
        b_field = b_field.astype(dtype)
        if not isinstance(m0, jax_core.Tracer) and not bool(jnp.all(jnp.isfinite(m0))):
            raise ValueError("reference_magnetization_a_per_m must be finite.")
        if not isinstance(b_field, jax_core.Tracer) and not bool(
            jnp.all(jnp.isfinite(b_field))
        ):
            raise ValueError("magnetic_field_t must be finite.")
        self.elastic = elastic
        self.reference_magnetization_a_per_m = m0
        self.magnetic_field_t = b_field


@final
class HMSEHyperelasticLaw(HyperelasticLaw, NonTrainableState):
    """Pointwise ideal Hard-Magnetic Soft Elastomer law under a uniform magnetic field.

    Composes an elastic :class:`NeoHookeanParameters` or :class:`HyperelasticLaw`
    with Zhao et al. (2019) magnetic free energy ``Psi_mag(F) = -(F M_0) . B``,
    asymmetric first Piola stress ``P_mag = -B (x) M_0``, asymmetric Cauchy stress
    ``sigma_mag = -J^{-1} B (x) (F M_0)``, and exact zero magnetic tangent
    ``dP_mag / dF = 0``.
    """

    parameters: HMSEParameters

    @checked
    def __init__(self, parameters: HMSEParameters, /) -> None:
        self.parameters = parameters

    def evaluate(self, deformation_gradient: ArrayLike, /) -> HyperelasticResponse:
        kinematics = finite_strain_kinematics(deformation_gradient)
        elastic = self.parameters.elastic
        if isinstance(elastic, NeoHookeanParameters):
            elastic_resp = neo_hookean_response(kinematics, elastic)
        else:
            elastic_resp = elastic.evaluate(kinematics.deformation_gradient)
        m0 = self.parameters.reference_magnetization_a_per_m
        b_field = self.parameters.magnetic_field_t
        dtype = jnp.result_type(elastic_resp.first_piola.dtype, m0.dtype, b_field.dtype)
        psi_mag = hmse_magnetic_reference_energy(kinematics, m0, b_field).astype(dtype)
        p_mag = hmse_magnetic_first_piola(kinematics, m0, b_field).astype(dtype)
        sigma_mag = first_piola_to_cauchy(kinematics, p_mag).astype(dtype)
        mag_admissible = jnp.all(jnp.isfinite(m0)) & jnp.all(jnp.isfinite(b_field))
        material_admissible = elastic_resp.material_admissible & mag_admissible
        admissible = elastic_resp.kinematic_admissible & material_admissible
        nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
        psi_total = jnp.where(
            admissible,
            elastic_resp.reference_energy_density.astype(dtype) + psi_mag,
            nan_scalar,
        )
        p_total = jnp.where(
            admissible[..., None, None],
            elastic_resp.first_piola.astype(dtype) + p_mag,
            nan_scalar,
        )
        sigma_total = jnp.where(
            admissible[..., None, None],
            elastic_resp.cauchy_stress.astype(dtype) + sigma_mag,
            nan_scalar,
        )
        tangent_total = jnp.where(
            admissible[..., None, None, None, None],
            elastic_resp.tangent.astype(dtype),
            nan_scalar,
        )
        return HyperelasticResponse(
            kinematics,
            psi_total,
            p_total,
            sigma_total,
            tangent_total,
            elastic_resp.kinematic_admissible,
            material_admissible,
            admissible,
        )


@final
class HMSEMPMParameters(StrictModule, NonTrainableState):
    """Dynamic parameters composing base MPM parameters with HMSE magnetization and field."""

    base_parameters: HMSEMPMBaseParameters
    reference_magnetization_a_per_m: Array
    magnetic_field_t: Array

    def __init__(
        self,
        base_parameters: HMSEMPMBaseParameters,
        reference_magnetization_a_per_m: ConvertibleToArray,
        magnetic_field_t: ConvertibleToArray,
        /,
    ) -> None:
        m0 = _as_real_float(
            reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
        )
        b_field = _as_real_float(magnetic_field_t, "magnetic_field_t")
        if m0.ndim < 1 or m0.shape[-1] != _VEC3_DIM:
            raise ValueError(
                f"reference_magnetization_a_per_m must have trailing shape (3,); got {m0.shape}."
            )
        if b_field.ndim < 1 or b_field.shape[-1] != _VEC3_DIM:
            raise ValueError(
                f"magnetic_field_t must have trailing shape (3,); got {b_field.shape}."
            )
        dtype = jnp.result_type(m0.dtype, b_field.dtype)
        self.base_parameters = base_parameters
        self.reference_magnetization_a_per_m = m0.astype(dtype)
        self.magnetic_field_t = b_field.astype(dtype)


@final
class HMSEMPMConstitutivePlan(AbstractImplicitMPMConstitutivePlan):
    """Hard-Magnetic Soft Elastomer MPM/FEM constitutive wrapper for any base implicit plan.

    Adds the exact Zhao et al. (2019) reference magnetic energy ``-(F M_0) . B``
    and asymmetric first Piola stress ``-B (x) M_0`` to ``base``. Because
    ``dP_mag / dF == 0`` for a uniform prescribed field, the algorithmic tangent
    and acoustic wave speed bound are identically those of ``base``.
    Compatible with both MPM dynamics and :class:`FiniteStrainConstitutiveModel`.
    """

    base: AbstractImplicitMPMConstitutivePlan
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(self, base: AbstractImplicitMPMConstitutivePlan, /) -> None:
        if base.dimension not in (2, 3):
            raise ValueError(
                "HMSEMPMConstitutivePlan supports 2-D plane strain and 3-D base plans."
            )
        self.base = base
        self.dimension = base.dimension
        self.kinematics = base.kinematics
        self.state_shape = base.state_shape
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=base.capabilities.stateful,
            has_free_energy=base.capabilities.has_free_energy,
            has_algorithmic_tangent=base.capabilities.has_algorithmic_tangent,
            has_dissipation=base.capabilities.has_dissipation,
            has_tension_compression_split=base.capabilities.has_tension_compression_split,
            supports_implicit=base.capabilities.supports_implicit,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "hmse-mpm-constitutive",
                "base": base.plan_id,
                "dimension": base.dimension,
                "kinematics": base.kinematics,
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return self.base.initialize_state(batch_shape, dtype)

    def _augment_response(
        self,
        deformation: Array,
        base_response: MPMConstitutiveResponse,
        parameters: HMSEMPMParameters,
        /,
    ) -> MPMConstitutiveResponse:
        if deformation.shape[-2:] != (self.dimension, self.dimension):
            raise ValueError(
                f"Deformation gradients must end in ({self.dimension}, {self.dimension}); "
                f"got {deformation.shape}."
            )
        batch_shape = deformation.shape[:-2]
        dtype = base_response.first_piola.dtype
        f_3d = _embed_3d(deformation.astype(dtype))
        m0 = _broadcast_vec3(
            parameters.reference_magnetization_a_per_m,
            batch_shape,
            dtype,
            "reference_magnetization_a_per_m",
        )
        b_vec = _broadcast_vec3(
            parameters.magnetic_field_t, batch_shape, dtype, "magnetic_field_t"
        )
        fm0 = ein.contract(
            "...ij,...j->...i", f_3d, m0, use_blas=False, precision=_PRECISION
        )
        psi_mag = -jnp.sum(fm0 * b_vec, axis=-1)
        p_mag_3d = -ein.contract(
            "...i,...j->...ij", b_vec, m0, use_blas=False, precision=_PRECISION
        )
        p_mag = p_mag_3d[..., : self.dimension, : self.dimension]
        mag_finite = (
            jnp.all(jnp.isfinite(m0), axis=-1)
            & jnp.all(jnp.isfinite(b_vec), axis=-1)
            & jnp.isfinite(psi_mag)
            & jnp.all(jnp.isfinite(p_mag), axis=(-2, -1))
        )
        successful = base_response.successful & mag_finite
        admissible = base_response.admissible & mag_finite
        zero = jnp.asarray(0.0, dtype=dtype)
        first_piola = jnp.where(
            successful[..., None, None],
            base_response.first_piola + p_mag,
            zero,
        )
        energy = jnp.where(
            successful,
            base_response.reference_energy_density + psi_mag,
            zero,
        )
        speed = jnp.where(successful, base_response.maximum_wave_speed, zero)
        diagnostics = {
            **base_response.diagnostics,
            "magnetic_reference_energy": jnp.where(successful, psi_mag, zero),
        }
        return MPMConstitutiveResponse(
            first_piola,
            base_response.trial_state,
            energy,
            speed,
            dissipation_increment=base_response.dissipation_increment,
            branch_code=base_response.branch_code,
            suggested_step=base_response.suggested_step,
            successful=successful,
            admissible=admissible,
            diagnostics=diagnostics,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: HMSEMPMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        deformation = jnp.asarray(deformation_gradient)
        base_response = self.base.evaluate(
            deformation,
            committed_state,
            reference_density,
            parameters.base_parameters,
            time,
            step_size,
        )
        return self._augment_response(deformation, base_response, parameters)

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: HMSEMPMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        deformation = jnp.asarray(deformation_gradient)
        base_lin = self.base.evaluate_linearized(
            deformation,
            committed_state,
            reference_density,
            parameters.base_parameters,
            time,
            step_size,
        )
        response = self._augment_response(deformation, base_lin.response, parameters)
        tangent_ok = base_lin.tangent_successful & response.successful
        tangent = jnp.where(
            tangent_ok[..., None, None, None, None],
            base_lin.algorithmic_tangent,
            jnp.zeros_like(base_lin.algorithmic_tangent),
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, tangent_ok)


def _resolve_mpm_deformation(
    raw_deformation: MagneticActuationState,
    count: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    if raw_deformation is None:
        return jnp.broadcast_to(jnp.eye(3, dtype=dtype)[None, :, :], (count, 3, 3))
    f_arr = _as_real_float_actuation(raw_deformation, "deformation_gradient").astype(
        dtype
    )
    f_3d = _embed_3d(f_arr)
    if f_3d.shape == (3, 3):
        return jnp.broadcast_to(f_3d[None, :, :], (count, 3, 3))
    if f_3d.shape == (count, 3, 3):
        return f_3d
    raise ValueError(
        f"deformation_gradient must have shape (3, 3), (2, 2), ({count}, 3, 3), or "
        f"({count}, 2, 2); got {f_arr.shape}."
    )


@final
class HMSEMPMGradientAcceleration(StrictModule, NonTrainableState):
    """Callable PyTree computing HMSE Kelvin body acceleration in MPM.

    Evaluates ``a_Kelvin = (1 / rho_0) (grad B(x))^T (F M_0)`` at current
    particle positions ``x``. Pass particle deformation gradients ``F`` directly
    as ``external_arguments`` or via a mapping
    ``{"deformation_gradient": F, "actuation_state": state}``. When omitted,
    ``F = I`` and the bound ``actuation_state`` are used.
    """

    __strict_contract__ = True

    provider: AbstractMagneticFieldProvider
    reference_magnetization_a_per_m: Array
    reference_density_kg_m3: Array
    actuation_state: MagneticActuationState
    acceleration_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        provider: AbstractMagneticFieldProvider,
        reference_magnetization_a_per_m: ConvertibleToArray,
        reference_density_kg_m3: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        /,
    ) -> None:
        m0 = _as_real_float(
            reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
        )
        if m0.ndim not in (1, 2) or m0.shape[-1] != _VEC3_DIM:
            raise ValueError(
                f"reference_magnetization_a_per_m must have shape (3,) or (P, 3); got {m0.shape}."
            )
        rho0 = _as_real_float(reference_density_kg_m3, "reference_density_kg_m3")
        if rho0.ndim > 1:
            raise ValueError(
                f"reference_density_kg_m3 must be scalar or 1-D (P,); got {rho0.shape}."
            )
        if not isinstance(m0, jax_core.Tracer) and not bool(jnp.all(jnp.isfinite(m0))):
            raise ValueError("reference_magnetization_a_per_m must be finite.")
        if not isinstance(rho0, jax_core.Tracer) and not bool(
            jnp.all(jnp.isfinite(rho0) & (rho0 > 0.0))
        ):
            raise ValueError("reference_density_kg_m3 must be finite and positive.")
        m0_fp: object = (
            array_tree_fingerprint(np.asarray(m0, dtype=np.float64))
            if not isinstance(m0, jax_core.Tracer)
            else {"shape": list(m0.shape), "dtype": str(m0.dtype)}
        )
        rho_fp: object = (
            array_tree_fingerprint(np.asarray(rho0, dtype=np.float64))
            if not isinstance(rho0, jax_core.Tracer)
            else {"shape": list(rho0.shape), "dtype": str(rho0.dtype)}
        )
        self.provider = provider
        self.reference_magnetization_a_per_m = m0
        self.reference_density_kg_m3 = rho0
        self.actuation_state = actuation_state
        self.acceleration_id = canonical_fingerprint(
            {
                "kind": "hmse-mpm-gradient-acceleration",
                "provider_id": provider.provider_id,
                "reference_magnetization_a_per_m": m0_fp,
                "reference_density_kg_m3": rho_fp,
            }
        )

    def __call__(
        self,
        time: Array,
        position: Array,
        velocity: Array,
        external_arguments: HMSEMPMExternalArguments = None,
        /,
    ) -> Array:
        del velocity
        pos = _as_real_float(position, "position")
        if pos.ndim != 2 or pos.shape[0] < 1 or pos.shape[1] not in (2, 3):
            raise ValueError(
                f"position must have shape (P, 2) or (P, 3) with P >= 1; got {pos.shape}."
            )
        count, dim = pos.shape
        dtype = pos.dtype
        if external_arguments is None:
            raw_f: MagneticActuationState = None
            act: MagneticActuationState = self.actuation_state
        elif isinstance(external_arguments, Mapping):
            raw_f = external_arguments.get("deformation_gradient")
            act = external_arguments.get("actuation_state", self.actuation_state)
        else:
            raw_f = external_arguments
            act = self.actuation_state
        f_3d = _resolve_mpm_deformation(raw_f, count, dtype)
        pos_3d = (
            pos
            if dim == 3
            else jnp.concatenate((pos, jnp.zeros((count, 1), dtype=dtype)), axis=-1)
        )
        sample = self.provider.evaluate(pos_3d, act, time)
        grad_b = sample.gradient_t_per_m.astype(dtype)
        m0 = _broadcast_vec3(
            self.reference_magnetization_a_per_m,
            (count,),
            dtype,
            "reference_magnetization_a_per_m",
        )
        m_deformed = ein.contract(
            "pij,pj->pi", f_3d, m0, use_blas=False, precision=_PRECISION
        )
        kelvin_force = ein.contract(
            "pji,pj->pi", grad_b, m_deformed, use_blas=False, precision=_PRECISION
        )
        rho0 = _broadcast_scalar_field(
            self.reference_density_kg_m3,
            (count,),
            dtype,
            "reference_density_kg_m3",
        )
        accel_3d = kelvin_force / rho0[:, None]
        return accel_3d if dim == 3 else accel_3d[:, :2]


@checked
def hmse_mpm_gradient_acceleration(
    provider: AbstractMagneticFieldProvider,
    reference_magnetization_a_per_m: ConvertibleToArray,
    reference_density_kg_m3: ConvertibleToArray,
    actuation_state: MagneticActuationState = None,
    /,
) -> HMSEMPMGradientAcceleration:
    """Create an MPM external acceleration for HMSE Kelvin gradient body forces.

    The returned :class:`HMSEMPMGradientAcceleration` satisfies the
    :data:`~phydrax.equations.ExternalMPMAcceleration` callable protocol and
    preserves PyTree differentiability through ``provider``,
    ``reference_magnetization_a_per_m``, and ``actuation_state``.
    """
    return HMSEMPMGradientAcceleration(
        provider,
        reference_magnetization_a_per_m,
        reference_density_kg_m3,
        actuation_state,
    )


@final
class _HMSEDensity(StrictModule, NonTrainableState):
    """Variational total energy density ``Psi_elastic(F) - (F M_0) . B(X + u)``."""

    field_name: str = eqx.field(static=True)
    elastic_parameters: NeoHookeanParameters | HyperelasticLaw
    field_provider: AbstractMagneticFieldProvider
    reference_magnetization_a_per_m: Array | None
    magnetization_fn: Callable[[Array], Array] | None
    actuation_state: MagneticActuationState
    time_s: Array

    def __call__(
        self,
        fields: Mapping[str, LocalFieldJet],
        geometry: LocalGeometry,
        context: FunctionalContext,
    ) -> Array:
        jet = fields[self.field_name]
        if jet.value is None or jet.gradient is None:
            raise ValueError(
                "HMSE variational density requires both displacement value and gradient."
            )
        displacement = jet.value
        gradient = jet.gradient
        ref_points = geometry.points
        if (
            gradient.ndim < 2
            or gradient.shape[-1] != gradient.shape[-2]
            or gradient.shape[-1] not in (2, 3)
        ):
            raise ValueError(
                "HMSE displacement gradients must end in a 2x2 or 3x3 square matrix."
            )
        dim = gradient.shape[-1]
        batch_shape = gradient.shape[:-2]
        if displacement.shape != batch_shape + (dim,):
            raise ValueError(
                f"HMSE displacement shape {displacement.shape} does not match "
                f"gradient batch {batch_shape} and dimension {dim}."
            )
        if ref_points.shape != displacement.shape:
            raise ValueError(
                f"HMSE geometry point shape {ref_points.shape} must match "
                f"displacement shape {displacement.shape}."
            )
        dtype = jnp.result_type(displacement.dtype, gradient.dtype, ref_points.dtype)
        disp = displacement.astype(dtype)
        grad = gradient.astype(dtype)
        pts = ref_points.astype(dtype)
        deformation_dim = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), grad.shape) + grad
        deformation_3d = _embed_3d(deformation_dim)
        current_points = pts + disp
        current_3d = (
            current_points
            if dim == 3
            else jnp.concatenate(
                (current_points, jnp.zeros(batch_shape + (1,), dtype=dtype)),
                axis=-1,
            )
        )
        n_points = math.prod(batch_shape) if batch_shape else 1
        eval_time = context.time.astype(dtype) + self.time_s.astype(dtype)
        sample = self.field_provider.evaluate(
            current_3d.reshape((n_points, _VEC3_DIM)),
            self.actuation_state,
            eval_time,
        )
        b_field = sample.field_t.astype(dtype).reshape(batch_shape + (_VEC3_DIM,))
        if self.magnetization_fn is not None:
            m0_raw = _as_real_float(
                self.magnetization_fn(pts), "reference_magnetization_a_per_m"
            )
            m0 = _broadcast_vec3(
                m0_raw, batch_shape, dtype, "reference_magnetization_a_per_m"
            )
        elif self.reference_magnetization_a_per_m is not None:
            m0 = _broadcast_vec3(
                self.reference_magnetization_a_per_m,
                batch_shape,
                dtype,
                "reference_magnetization_a_per_m",
            )
        else:
            raise RuntimeError("HMSE density missing reference magnetization.")
        fm0 = ein.contract(
            "...ij,...j->...i",
            deformation_3d,
            m0,
            use_blas=False,
            precision=_PRECISION,
        )
        psi_mag = -jnp.sum(fm0 * b_field, axis=-1)
        if isinstance(self.elastic_parameters, NeoHookeanParameters):
            psi_el = neo_hookean_reference_energy(
                deformation_3d, self.elastic_parameters
            ).astype(dtype)
        else:
            psi_el = self.elastic_parameters.evaluate(
                deformation_3d
            ).reference_energy_density.astype(dtype)
        return psi_el + psi_mag


def _elastic_fingerprint(
    elastic_parameters: NeoHookeanParameters | HyperelasticLaw, /
) -> object:
    if isinstance(elastic_parameters, NeoHookeanParameters):
        shear = elastic_parameters.shear_modulus
        lam = elastic_parameters.lame_lambda
        if isinstance(shear, jax_core.Tracer) or isinstance(lam, jax_core.Tracer):
            return {"kind": "neo-hookean", "traced": True}
        return {
            "kind": "neo-hookean",
            "shear_modulus": float(np.asarray(shear, dtype=np.float64)),
            "lame_lambda": float(np.asarray(lam, dtype=np.float64)),
        }
    return {"kind": "hyperelastic-law", "type": type(elastic_parameters).__qualname__}


def _is_magnetization_callable(
    value: ConvertibleToArray | Callable[[Array], Array], /
) -> TypeIs[Callable[[Array], Array]]:
    return callable(value)


def _pytree_fingerprint(value: object, /) -> object:
    """Return a deterministic, tracer-safe host fingerprint for an actuation PyTree."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, jax_core.Tracer):
        return {"traced": True, "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (Array, np.ndarray, np.generic)):
        return array_tree_fingerprint(np.asarray(value))
    if isinstance(value, Mapping):
        return {
            "mapping": [
                (str(key), _pytree_fingerprint(val))
                for key, val in sorted(value.items(), key=lambda item: str(item[0]))
            ]
        }
    if isinstance(value, (tuple, list)):
        return {
            "seq": type(value).__name__,
            "items": [_pytree_fingerprint(item) for item in value],
        }
    if jax.tree_util.is_tree_node(type(value)):
        leaves, treedef = jax.tree_util.tree_flatten(value)
        return {
            "pytree": f"{type(value).__module__}.{type(value).__qualname__}",
            "treedef": str(treedef),
            "leaves": [_pytree_fingerprint(leaf) for leaf in leaves],
        }
    return {
        "object": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def _callable_fingerprint(fn: Callable[[Array], Array], /) -> object:
    """Fingerprint a magnetization callable so distinct lambdas and closures never collide."""
    if isinstance(fn, FunctionType):
        code = fn.__code__
        closure_fp = [
            _pytree_fingerprint(cell.cell_contents) for cell in (fn.__closure__ or ())
        ]
        return {
            "kind": "function",
            "module": fn.__module__,
            "qualname": fn.__qualname__,
            "code_bytes": code.co_code.hex(),
            "consts": [repr(c) for c in code.co_consts],
            "names": list(code.co_names),
            "varnames": list(code.co_varnames),
            "freevars": list(code.co_freevars),
            "defaults": _pytree_fingerprint(fn.__defaults__),
            "kwdefaults": _pytree_fingerprint(fn.__kwdefaults__),
            "closure": closure_fp,
        }
    if isinstance(fn, functools.partial):
        return {
            "kind": "partial",
            "func": (
                _callable_fingerprint(fn.func)
                if isinstance(fn.func, FunctionType)
                else f"{type(fn.func).__module__}.{type(fn.func).__qualname__}"
            ),
            "args": _pytree_fingerprint(fn.args),
            "keywords": _pytree_fingerprint(fn.keywords),
        }
    return {
        "kind": "callable-object",
        "type": f"{type(fn).__module__}.{type(fn).__qualname__}",
        "state": _pytree_fingerprint(fn),
    }


def _resolve_reference_magnetization(
    reference_magnetization_a_per_m: ConvertibleToArray | Callable[[Array], Array], /
) -> tuple[Array | None, Callable[[Array], Array] | None, object]:
    if _is_magnetization_callable(reference_magnetization_a_per_m):
        return (
            None,
            reference_magnetization_a_per_m,
            _callable_fingerprint(reference_magnetization_a_per_m),
        )
    m0_arr = _normalize_vec3(
        reference_magnetization_a_per_m, "reference_magnetization_a_per_m"
    )
    if not isinstance(m0_arr, jax_core.Tracer):
        m0_np = np.asarray(m0_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(m0_np))):
            raise ValueError("reference_magnetization_a_per_m must be finite.")
        return m0_arr, None, array_tree_fingerprint(m0_np)
    return m0_arr, None, {"shape": list(m0_arr.shape), "dtype": str(m0_arr.dtype)}


@checked
def hmse_functional(
    field_name: str,
    elastic_parameters: NeoHookeanParameters | HyperelasticLaw,
    field_provider: AbstractMagneticFieldProvider,
    reference_magnetization_a_per_m: ConvertibleToArray | Callable[[Array], Array],
    actuation_state: MagneticActuationState = None,
    /,
    *,
    time_s: ConvertibleToArray = 0.0,
    region: str = "body",
    functional_id: str = "hmse-equilibrium",
) -> Functional:
    r"""Build a variational HMSE energy functional ``int [Psi_el(F) - (F M_0) . B(X + u)] dV``.

    Lowering with :func:`~phydrax.equations.finite_element_form_from_functional`
    yields exact asymmetric first Piola stress ``P_mag = -B (x) M_0``, exact
    Kelvin gradient body force ``(grad B)^T (F M_0)``, and the exact consistent
    Jacobian tangent for spatially uniform and non-uniform magnetic fields.
    """
    if not isinstance(field_name, str):
        raise TypeError(f"field_name must be a str; got {type(field_name).__name__}.")
    if not field_name:
        raise ValueError("field_name must be non-empty.")
    time_arr = _normalize_scalar(time_s, "time_s")
    m0_arr, m0_fn, m0_fp = _resolve_reference_magnetization(
        reference_magnetization_a_per_m
    )
    time_fp: object = (
        float(np.asarray(time_arr, dtype=np.float64))
        if not isinstance(time_arr, jax_core.Tracer)
        else {"traced": True, "dtype": str(time_arr.dtype)}
    )
    density = _HMSEDensity(
        field_name=field_name,
        elastic_parameters=elastic_parameters,
        field_provider=field_provider,
        reference_magnetization_a_per_m=m0_arr,
        magnetization_fn=m0_fn,
        actuation_state=actuation_state,
        time_s=time_arr,
    )
    return Functional(
        functional_id,
        (
            LocalIntegralTerm(
                "hmse-stored-energy",
                region=region,
                fields=(FieldJetSpec(field_name, value=True, gradient=True),),
                density=density,
                density_id=canonical_fingerprint(
                    {
                        "kind": "hmse-reference-energy",
                        "elastic": _elastic_fingerprint(elastic_parameters),
                        "provider_id": field_provider.provider_id,
                        "reference_magnetization_a_per_m": m0_fp,
                        "actuation_state": _pytree_fingerprint(actuation_state),
                        "time_s": time_fp,
                    }
                ),
            ),
        ),
        variable_fields=(field_name,),
    )


@checked
def hmse_form(
    field_name: str,
    elastic_parameters: NeoHookeanParameters | HyperelasticLaw,
    field_provider: AbstractMagneticFieldProvider,
    reference_magnetization_a_per_m: ConvertibleToArray | Callable[[Array], Array],
    actuation_state: MagneticActuationState = None,
    /,
    *,
    time_s: ConvertibleToArray = 0.0,
    form_id: str = "hmse-equilibrium",
) -> FiniteElementForm:
    """Build a compiled-ready HMSE variational :class:`FiniteElementForm`."""
    functional = hmse_functional(
        field_name,
        elastic_parameters,
        field_provider,
        reference_magnetization_a_per_m,
        actuation_state,
        time_s=time_s,
        functional_id=form_id,
    )
    return finite_element_form_from_functional(
        functional,
        {field_name: field_name},
        {"body": None},
        form_id=form_id,
    )


__all__ = [
    "HMSEHyperelasticLaw",
    "HMSEMPMConstitutivePlan",
    "HMSEMPMGradientAcceleration",
    "HMSEMPMParameters",
    "HMSEParameters",
    "hmse_form",
    "hmse_functional",
    "hmse_magnetic_body_torque",
    "hmse_magnetic_cauchy",
    "hmse_magnetic_first_piola",
    "hmse_magnetic_reference_energy",
    "hmse_mpm_gradient_acceleration",
]
