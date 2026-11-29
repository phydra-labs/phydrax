#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Advanced geotechnical MPM constitutive plans and wrappers.

Implements:
  - ``ViscoplasticMPMWrapperPlan``: Perzyna overstress and Duvaut-Lions
    exponential relaxation wrappers around any elastoplastic MPM plan.
  - ``MuIModifiedCamClayMPMConstitutivePlan``: rate-dependent ``mu(I)``-Modified
    Cam-Clay combining the MCC elliptic cap with inertial critical-state friction.
  - ``SANISANDMSMPMConstitutivePlan``: objective finite-strain Hencky SANISAND-MS
    cyclic bounding-surface plasticity with fabric-dilatancy and memory surface.
  - ``StateDependentGeotechMPMConstitutivePlan``: void-ratio state-parameter
    Drucker-Prager / Mohr-Coulomb with ``C^2`` Abbo-Sloan / Willam-Warnke rounded
    Lode-angle plastic potential.
  - ``StructuredSubloadingMCCMPMConstitutivePlan``: structured/subloading MCC
    tracking structure ratio ``R* in (0, 1]`` and subloading ratio ``R in (0, 1]``.
  - ``StrainSofteningMohrCoulombMPMPlan``: piecewise-linear strain-softening
    Mohr-Coulomb composable with ``NonlocalSofteningPlan`` and
    ``ViscoplasticMPMWrapperPlan``.
  - ``TensileVolumeMemoryMPMWrapper``: Pradhana et al. tensile volume-gain memory
    (``v_gain``) for granular bulking and smooth re-compaction.
"""

from __future__ import annotations

from math import pi, prod
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    AbstractMPMConstitutivePlan,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...linalg import (
    determinant_small_linear,
    hermitian_exp,
    hermitian_log,
    polar_rotation3,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...nonlinear import LocalRootPlan, VectorLocalRootPlan
from ...nonlinear._domain_cond import domain_cond
from ...typing import checked, parse
from ._mpm_cam_clay import ModifiedCamClayMPMConstitutivePlan
from ._mpm_geomechanics import DruckerPragerMPMConstitutivePlan, NonlocalSofteningPlan
from ._mpm_mohr_coulomb import _plane_normals, MohrCoulombMPMConstitutivePlan
from ._mpm_plasticity import FiniteStrainJ2MPMConstitutivePlan
from ._mpm_snow_fluid import NonAssociativeCamClayMPMConstitutivePlan
from ._principal_hencky import (
    _positive_metric,
    elastic_principal_metric,
    evaluate_principal_point,
    initialize_metric_state,
    initialize_state_from_stress,
    pack_metric,
    PrestressedMaterialState,
    principal_trial,
    unpack_metric,
)


ViscoplasticFormulation: TypeAlias = Literal["perzyna", "duvaut-lions"]
LodeAngleFormulation: TypeAlias = Literal["abbo-sloan", "willam-warnke"]

_SOLVE3 = SmallLinearSolvePlan(3)
_PERZYNA_ROOT_F64 = LocalRootPlan(
    maximum_steps=30,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="perzyna-implicit-relaxation-f64",
)
_PERZYNA_ROOT_F32 = LocalRootPlan(
    maximum_steps=30,
    tolerance=1.0e-6,
    minimum_derivative=1.0e-12,
    plan_id="perzyna-implicit-relaxation-f32",
)
_SSMC_ROOT_F64 = LocalRootPlan(
    maximum_steps=30,
    tolerance=1.0e-11,
    minimum_derivative=1.0e-14,
    plan_id="ssmc-implicit-softening-f64",
)
_SSMC_ROOT_F32 = LocalRootPlan(
    maximum_steps=30,
    tolerance=1.0e-5,
    minimum_derivative=1.0e-12,
    plan_id="ssmc-implicit-softening-f32",
)
_MUI_MCC_ROOT = VectorLocalRootPlan(
    3, maximum_steps=40, tolerance=1.0e-10, plan_id="mu-i-mcc-principal-return"
)
_SUBLOADING_ROOT = VectorLocalRootPlan(
    3, maximum_steps=40, tolerance=1.0e-10, plan_id="structured-subloading-mcc-return"
)
_STATE_DEP_ROOT = VectorLocalRootPlan(
    4, maximum_steps=40, tolerance=1.0e-10, plan_id="state-dependent-geotech-return"
)


def _scalar_real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.shape != ():
        raise ValueError(f"{name} must be a finite scalar.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    if isinstance(array, Tracer):
        return eqx.error_if(
            array, ~jnp.isfinite(array), f"{name} must be a finite scalar."
        )
    if not bool(jnp.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar.")
    return array


def _validate_admissible[T](values: T, invalid: Array, message: str, /) -> T:
    if isinstance(invalid, Tracer):
        return eqx.error_if(values, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return values


def _safe_sqrt(sq: Array, /) -> Array:
    pos = sq > 0.0
    return jnp.where(
        pos,
        jnp.sqrt(jnp.where(pos, sq, jnp.ones_like(sq))),
        jnp.zeros_like(sq),
    )


def _require_hencky_metric_base_plan(
    base_plan: AbstractMPMConstitutivePlan,
    wrapper_name: str,
    /,
    *,
    allow_nonlinear_mcc: bool,
    allow_viscoplastic: bool,
) -> None:
    """Enforce the 3-D reference ``C_p^{-1}`` Hencky metric state contract."""
    linear_hencky_types: tuple[type[AbstractMPMConstitutivePlan], ...] = (
        FiniteStrainJ2MPMConstitutivePlan,
        DruckerPragerMPMConstitutivePlan,
        MohrCoulombMPMConstitutivePlan,
        NonAssociativeCamClayMPMConstitutivePlan,
        MuIModifiedCamClayMPMConstitutivePlan,
        StateDependentGeotechMPMConstitutivePlan,
        StructuredSubloadingMCCMPMConstitutivePlan,
        StrainSofteningMohrCoulombMPMPlan,
    )
    if isinstance(base_plan, linear_hencky_types):
        return
    if allow_nonlinear_mcc and isinstance(base_plan, ModifiedCamClayMPMConstitutivePlan):
        return
    if allow_viscoplastic and isinstance(base_plan, ViscoplasticMPMWrapperPlan):
        _require_hencky_metric_base_plan(
            base_plan.base_plan,
            wrapper_name,
            allow_nonlinear_mcc=False,
            allow_viscoplastic=False,
        )
        return
    raise ValueError(
        f"{wrapper_name} requires a 3-D C_p^-1 Hencky elastoplastic base plan; "
        f"got {type(base_plan).__name__}."
    )


def _piecewise_linear(x: Array, knots: Array, values: Array) -> Array:
    """Branchless clamped piecewise-linear evaluation using ``searchsorted``."""
    count = knots.shape[0]
    if count == 1:
        return jnp.broadcast_to(values[0], x.shape)
    x_clamped = jnp.clip(x, knots[0], knots[-1])
    upper = jnp.clip(jnp.searchsorted(knots, x_clamped, side="right"), 1, count - 1)
    lower = upper - 1
    k0 = knots[lower]
    k1 = knots[upper]
    span = jnp.where(k1 > k0, k1 - k0, jnp.ones_like(k0))
    t = jnp.clip((x_clamped - k0) / span, 0.0, 1.0)
    return (1.0 - t) * values[lower] + t * values[upper]


# ---------------------------------------------------------------------------
# 1. ViscoplasticMPMWrapperPlan (Perzyna & Duvaut-Lions)
# ---------------------------------------------------------------------------


def _hencky_elastic_trial(
    deformation: Array,
    packed_metric: Array,
    shear_modulus: Array,
    bulk_modulus: Array,
) -> tuple[Array, Array, Array]:
    """Compute trial Kirchhoff stress, first Piola stress, and validity."""
    dtype = deformation.dtype
    identity = jnp.eye(3, dtype=dtype)
    metric = unpack_metric(packed_metric)
    kin = solve_small_linear(_SOLVE3, deformation, jnp.zeros_like(deformation))
    admitted = kin.successful & (kin.determinant > 0.0) & _positive_metric(metric)
    b_trial = deformation @ metric @ deformation.T
    log_b = hermitian_log(jnp.where(admitted, b_trial, identity), tolerance=0.0)
    eps = 0.5 * log_b.value
    tr_eps = jnp.trace(eps)
    tau = (
        2.0 * shear_modulus * (eps - (tr_eps / 3.0) * identity)
        + bulk_modulus * tr_eps * identity
    )
    stress_solve = solve_small_linear(_SOLVE3, deformation, tau.T)
    valid = admitted & log_b.valid & stress_solve.successful
    return tau, stress_solve.value.T, valid


def _pullback_metric_from_tau(
    deformation: Array,
    tau: Array,
    shear_modulus: Array,
    bulk_modulus: Array,
) -> tuple[Array, Array]:
    """Invert isotropic Hencky elasticity and pull ``B_e`` back to ``C_p^{-1}``."""
    dtype = tau.dtype
    identity = jnp.eye(3, dtype=dtype)
    mean = jnp.trace(tau) / 3.0
    eps_e = (tau - mean * identity) / (2.0 * shear_modulus) + (
        mean / (3.0 * bulk_modulus)
    ) * identity
    b_e = hermitian_exp(2.0 * eps_e)
    left = solve_small_linear(_SOLVE3, deformation, b_e.value)
    right = solve_small_linear(_SOLVE3, deformation, left.value.T)
    metric = right.value.T
    valid = b_e.valid & left.successful & right.successful & _positive_metric(metric)
    return pack_metric(metric), valid


def _perzyna_relaxation_fraction(r_vp: Array, exponent: Array, dtype: DTypeLike) -> Array:
    """Solve ``theta = r_vp * (1 - theta)^N`` for ``theta in [0, 1]``."""
    zero = jnp.zeros_like(r_vp)
    one = jnp.ones_like(r_vp)
    positive = r_vp > 0.0
    safe_r = jnp.where(positive, r_vp, one)
    # Closed form for linear Perzyna (N = 1).
    linear_theta = jnp.where(
        safe_r > 1.0,
        one / (one + one / safe_r),
        safe_r / (one + safe_r),
    )

    def solve_nonlinear(_: None) -> Array:
        # Solve s + r_vp * s^N - 1 = 0 where s = 1 - theta in (0, 1).
        root_plan = (
            _PERZYNA_ROOT_F32
            if jnp.dtype(dtype) == jnp.dtype(jnp.float32)
            else _PERZYNA_ROOT_F64
        )
        guess = jax.lax.stop_gradient(one / (one + safe_r ** (one / exponent)))

        def residual(s: Array) -> Array:
            s_pos = jnp.maximum(s, 0.0)
            return s + safe_r * (s_pos**exponent) - one

        s_root = root_plan.solve(residual, guess)
        return jnp.clip(one - s_root, 0.0, 1.0)

    theta = jax.lax.cond(
        jnp.abs(exponent - 1.0) <= 1.0e-12,
        lambda _: linear_theta,
        solve_nonlinear,
        None,
    )
    return jnp.where(positive, theta, zero)


@final
class ViscoplasticMPMWrapperPlan(AbstractImplicitMPMConstitutivePlan):
    """Perzyna or Duvaut-Lions viscoplastic wrapper around any elastoplastic MPM plan.

    Supports both ``"duvaut-lions"`` (exact closed-form exponential relaxation
    between elastic trial stress ``tau_tr`` and rate-independent returned stress
    ``tau_ep``) and ``"perzyna"`` (unconditionally stable implicit overstress
    relaxation ``dlambda_vp = (dt / eta) * <f / sigma_ref>^N_vp``).
    Smoothly recovers rate-independent plasticity as ``viscosity -> 0`` and pure
    elasticity as ``viscosity -> inf``.
    """

    base_plan: AbstractMPMConstitutivePlan
    formulation: ViscoplasticFormulation = eqx.field(static=True)
    viscosity: Array = fixed_field()
    overstress_exponent: Array = fixed_field()
    reference_stress: Array = fixed_field()
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        base_plan: AbstractMPMConstitutivePlan,
        /,
        *,
        formulation: ViscoplasticFormulation = "duvaut-lions",
        viscosity: ArrayLike = 1.0e-3,
        overstress_exponent: ArrayLike = 1.0,
        reference_stress: ArrayLike = 1.0,
    ) -> None:
        formulation_ = parse(formulation, ViscoplasticFormulation, "formulation")
        eta = _scalar_real(viscosity, "viscosity")
        exponent = _scalar_real(overstress_exponent, "overstress_exponent")
        sigma_ref = _scalar_real(reference_stress, "reference_stress")
        eta, exponent, sigma_ref = _validate_admissible(
            (eta, exponent, sigma_ref),
            (eta < 0.0) | (exponent < 1.0) | (sigma_ref <= 0.0),
            "Viscoplastic wrapper parameters are inadmissible.",
        )
        _require_hencky_metric_base_plan(
            base_plan,
            "ViscoplasticMPMWrapperPlan",
            allow_nonlinear_mcc=False,
            allow_viscoplastic=False,
        )
        self.base_plan = base_plan
        self.formulation = formulation_
        self.viscosity = eta
        self.overstress_exponent = exponent
        self.reference_stress = sigma_ref
        self.dimension = base_plan.dimension
        self.kinematics = base_plan.kinematics
        self.state_shape = base_plan.state_shape
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=base_plan.capabilities.has_free_energy,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            has_tension_compression_split=base_plan.capabilities.has_tension_compression_split,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "viscoplastic-mpm-wrapper",
                "base_plan": base_plan.plan_id,
                "formulation": formulation_,
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return self.base_plan.initialize_state(tuple(batch_shape), dtype)

    def _point_blend(
        self,
        deformation: Array,
        state_old: Array,
        state_ep: Array,
        p_ep: Array,
        dlambda_ep: Array,
        shear_modulus: Array,
        bulk_modulus: Array,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        dtype = deformation.dtype
        identity = jnp.eye(3, dtype=dtype)
        eta = self.viscosity.astype(dtype)
        tau_tr, p_tr, trial_ok = _hencky_elastic_trial(
            deformation, state_old[:6], shear_modulus, bulk_modulus
        )
        tau_ep = p_ep @ deformation.T
        delta_tau = tau_tr - tau_ep
        mean_dt = jnp.trace(delta_tau) / 3.0
        dev_dt = delta_tau - mean_dt * identity
        sq_over = 1.5 * jnp.sum(dev_dt * dev_dt) + mean_dt * mean_dt
        overstress = _safe_sqrt(sq_over)
        zero = jnp.zeros((), dtype=dtype)
        one = jnp.ones((), dtype=dtype)

        match self.formulation:
            case "duvaut-lions":
                has_visc = eta > 0.0
                safe_eta = jnp.where(has_visc, eta, one)
                ratio = jnp.where(dt > 0.0, dt / safe_eta, zero)
                weight = jnp.where(
                    has_visc,
                    jnp.where(dt > 0.0, -jnp.expm1(-ratio), zero),
                    one,
                )
            case "perzyna":
                has_visc = eta > 0.0
                safe_eta = jnp.where(has_visc, eta, one)
                n_vp = self.overstress_exponent.astype(dtype)
                s_ref = self.reference_stress.astype(dtype)
                eff_dlam = jnp.where(
                    dlambda_ep > 0.0, dlambda_ep, overstress / (3.0 * shear_modulus)
                )
                active_plastic = (overstress > 0.0) & (eff_dlam > 0.0) & (dt > 0.0)
                r_vp = jnp.where(
                    active_plastic & has_visc,
                    (dt / (safe_eta * jnp.where(active_plastic, eff_dlam, one)))
                    * (overstress / s_ref) ** n_vp,
                    zero,
                )
                theta_visc = _perzyna_relaxation_fraction(r_vp, n_vp, dtype)
                weight = jnp.where(
                    active_plastic,
                    jnp.where(has_visc, theta_visc, one),
                    zero,
                )
            case _:
                assert_never(self.formulation)

        decay = one - weight
        tau_vp = decay * tau_tr + weight * tau_ep
        p_vp = decay * p_tr + weight * p_ep
        packed_metric, pullback_ok = _pullback_metric_from_tau(
            deformation, tau_vp, shear_modulus, bulk_modulus
        )
        scalars_vp = decay * state_old[6:] + weight * state_ep[6:]
        state_vp = jnp.concatenate((packed_metric, scalars_vp), axis=0)

        # Compute Hencky free energy directly from tau_vp and thermodynamic
        # viscoplastic dissipation tau_vp : (weight * d_eps_ep).
        mean_vp = jnp.trace(tau_vp) / 3.0
        dev_vp = tau_vp - mean_vp * identity
        energy_vp = jnp.sum(dev_vp * dev_vp) / (4.0 * shear_modulus) + (
            mean_vp * mean_vp
        ) / (2.0 * bulk_modulus)
        d_eps_ep = (
            dev_dt / (2.0 * shear_modulus) + (mean_dt / (3.0 * bulk_modulus)) * identity
        )
        dissipation_vp = jnp.maximum(jnp.sum(tau_vp * (weight * d_eps_ep)), zero)
        dlambda_vp = weight * dlambda_ep
        return (
            p_vp,
            state_vp,
            energy_vp,
            dissipation_vp,
            weight,
            dlambda_vp,
            trial_ok & pullback_ok,
        )

    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        ep = self.base_plan.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        dtype = deformation.dtype
        shape = deformation.shape[:-2]
        width = int(prod(self.state_shape))
        state_old = jnp.asarray(committed_state, dtype=dtype).reshape((-1, width))
        state_ep = ep.trial_state.reshape((-1, width))
        flat_f = deformation.reshape((-1, 3, 3))
        flat_p_ep = ep.first_piola.reshape((-1, 3, 3))
        dlam_diag = ep.diagnostics.get("plastic_multiplier")
        flat_dlam = (
            jnp.zeros((flat_f.shape[0],), dtype=dtype)
            if dlam_diag is None
            else dlam_diag.reshape((-1,)).astype(dtype)
        )
        shear = jnp.asarray(parameters.shear_modulus, dtype=dtype)
        bulk = jnp.asarray(parameters.bulk_modulus, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)

        p_vp, state_vp, energy_vp, diss_vp, weight, dlam_vp, blend_ok = jax.vmap(
            lambda f, h0, h1, p1, dl: self._point_blend(
                f, h0, h1, p1, dl, shear, bulk, dt
            )
        )(flat_f, state_old, state_ep, flat_p_ep, flat_dlam)
        valid = ep.successful.reshape((-1,)) & blend_ok
        p_out = jnp.where(valid[:, None, None], p_vp, jnp.zeros_like(p_vp))
        s_out = jnp.where(valid[:, None], state_vp, state_old)
        diagnostics = dict(ep.diagnostics)
        diagnostics["viscoplastic_relaxation_weight"] = weight.reshape(shape)
        diagnostics["viscoplastic_multiplier"] = dlam_vp.reshape(shape)
        return MPMConstitutiveResponse(
            p_out.reshape(shape + (3, 3)),
            s_out.reshape(shape + self.state_shape),
            jnp.where(valid, energy_vp, 0.0).reshape(shape),
            ep.maximum_wave_speed,
            dissipation_increment=jnp.where(valid, diss_vp, 0.0).reshape(shape),
            branch_code=ep.branch_code,
            suggested_step=ep.suggested_step,
            successful=valid.reshape(shape),
            admissible=(ep.admissible.reshape((-1,)) & blend_ok).reshape(shape),
            diagnostics=diagnostics,
        )

    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )

        def point_stress(f: Array, h: Array, rho: Array) -> Array:
            return self.evaluate(
                f[None, ...], h[None, ...], rho[None], parameters, time, step_size
            ).first_piola[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1,) + self.state_shape),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 2. MuIModifiedCamClayMPMConstitutivePlan
# ---------------------------------------------------------------------------


@final
class MuIModifiedCamClayParameters(StrictModule, NonTrainableState):
    """Parameters for rate-dependent ``mu(I)``-Modified Cam-Clay granular/snow plasticity."""

    shear_modulus: Array
    bulk_modulus: Array
    mu_s: Array
    mu_2: Array
    inertial_scale: Array
    grain_diameter: Array
    grain_density: Array
    compression_ratio: Array
    tensile_cohesion: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        mu_s: ArrayLike,
        mu_2: ArrayLike,
        inertial_scale: ArrayLike,
        grain_diameter: ArrayLike,
        grain_density: ArrayLike,
        compression_ratio: ArrayLike,
        /,
        *,
        tensile_cohesion: ArrayLike = 0.0,
    ) -> None:
        g = _scalar_real(shear_modulus, "shear_modulus")
        k = _scalar_real(bulk_modulus, "bulk_modulus")
        ms = _scalar_real(mu_s, "mu_s")
        m2 = _scalar_real(mu_2, "mu_2")
        i0 = _scalar_real(inertial_scale, "inertial_scale")
        d = _scalar_real(grain_diameter, "grain_diameter")
        rhos = _scalar_real(grain_density, "grain_density")
        comp = _scalar_real(compression_ratio, "compression_ratio")
        pt = _scalar_real(tensile_cohesion, "tensile_cohesion")
        g, k, ms, m2, i0, d, rhos, comp, pt = _validate_admissible(
            (g, k, ms, m2, i0, d, rhos, comp, pt),
            (g <= 0.0)
            | (k <= 0.0)
            | (ms <= 0.0)
            | (m2 < ms)
            | (i0 <= 0.0)
            | (d <= 0.0)
            | (rhos <= 0.0)
            | (comp <= 0.0)
            | (pt < 0.0),
            "mu(I)-MCC parameters are inadmissible.",
        )
        self.shear_modulus = g
        self.bulk_modulus = k
        self.mu_s = ms
        self.mu_2 = m2
        self.inertial_scale = i0
        self.grain_diameter = d
        self.grain_density = rhos
        self.compression_ratio = comp
        self.tensile_cohesion = pt


def _mui_mcc_principal(
    eigenvalues: Array,
    data: tuple[tuple[MuIModifiedCamClayParameters, Array, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    (par, dt, jac), scalars = data
    dtype = eigenvalues.dtype
    sqrt3 = jnp.sqrt(jnp.asarray(3.0, dtype=dtype))
    g = par.shear_modulus.astype(dtype)
    k = par.bulk_modulus.astype(dtype)
    ms = par.mu_s.astype(dtype)
    m2 = par.mu_2.astype(dtype)
    i0 = par.inertial_scale.astype(dtype)
    diam = par.grain_diameter.astype(dtype)
    rho_s = par.grain_density.astype(dtype)
    comp = par.compression_ratio.astype(dtype)
    pt = par.tensile_cohesion.astype(dtype)
    pc_old, e0 = scalars[0], scalars[1]

    admitted = (pc_old > 0.0) & (e0 >= 0.0) & (jac > 0.0) & (dt >= 0.0)
    safe_pc = jnp.where(admitted, pc_old, jnp.ones_like(pc_old))
    _, _, p_tr, q_tr, s_tr = principal_trial(eigenvalues, g, k)
    m_static = sqrt3 * ms
    f_tr = (q_tr / m_static) ** 2 + (p_tr + pt) * (p_tr - safe_pc)
    scale = jnp.maximum(safe_pc, jnp.maximum(jnp.abs(p_tr), q_tr))
    tol = jnp.maximum(1.0e-10, 64.0 * jnp.finfo(dtype).eps)
    active = admitted & ((f_tr > tol * scale * scale) | (p_tr > safe_pc) | (p_tr < -pt))
    zero = jnp.zeros_like(p_tr)

    def m_inertial(p_val: Array, q_val: Array) -> tuple[Array, Array]:
        safe_dt = jnp.where(dt > 0.0, dt, jnp.ones_like(dt))
        d_eps_q = jnp.maximum(q_tr - q_val, zero) / (3.0 * g)
        gamma_dot = jnp.where(dt > 0.0, sqrt3 * d_eps_q / safe_dt, zero)
        p_phys = jnp.maximum(p_val / jac, 1.0e-6 * safe_pc)
        inertial = gamma_dot * diam * jnp.sqrt(rho_s / p_phys)
        mu_val = ms + (m2 - ms) * inertial / (i0 + inertial)
        return sqrt3 * mu_val, inertial

    def solve_plastic(operand: None) -> tuple[Array, Array, Array, Array, Array, Array]:
        del operand
        p_ref = jnp.maximum(safe_pc, 1.0)
        root_plan = VectorLocalRootPlan(
            3,
            maximum_steps=_MUI_MCC_ROOT.maximum_steps,
            tolerance=max(_MUI_MCC_ROOT.tolerance, 64.0 * float(jnp.finfo(dtype).eps)),
            plan_id="mu-i-mcc-principal-return",
        )

        def residual(x: Array) -> Array:
            pn, qn, gn = x[0], x[1], x[2]
            p_val = pn * p_ref
            q_val = qn * p_ref
            dlam = gn / p_ref
            m_val, _ = m_inertial(p_val, q_val)
            d_eps_v_p = (p_val - p_tr) / k
            pc_cur = safe_pc * jnp.exp(jnp.clip(-d_eps_v_p / comp, -20.0, 20.0))
            r_p = (p_val - p_tr + k * dlam * (2.0 * p_val - pc_cur + pt)) / p_ref
            r_q = (q_val - q_tr + 6.0 * g * dlam * q_val / (m_val * m_val)) / p_ref
            r_f = (q_val / m_val) ** 2 / (p_ref * p_ref) + ((p_val + pt) / p_ref) * (
                (p_val - pc_cur) / p_ref
            )
            return jnp.stack((r_p, r_q, r_f))

        p_guess = jnp.clip(p_tr, -0.9 * pt, safe_pc) / p_ref
        q_guess = 0.9 * jnp.maximum(q_tr, zero) / p_ref
        g_guess = jnp.asarray(1.0e-4, dtype=dtype)
        guess = jax.lax.stop_gradient(jnp.stack((p_guess, q_guess, g_guess)))
        sol, ev = root_plan.solve_with_diagnostics(residual, guess)
        p_val = sol[0] * p_ref
        q_val = jnp.maximum(sol[1] * p_ref, zero)
        dlam = jnp.maximum(sol[2] / p_ref, zero)
        _, inertial = m_inertial(p_val, q_val)
        d_eps_v_p = (p_val - p_tr) / k
        pc_cur = safe_pc * jnp.exp(jnp.clip(-d_eps_v_p / comp, -20.0, 20.0))
        kkt_ok = (sol[2] >= -tol) & (sol[1] >= -tol)
        return p_val, q_val, dlam, pc_cur, inertial, ev.converged & ev.finite & kkt_ok

    p_new, q_new, dlam, pc_new, inertial, root_ok = domain_cond(
        active,
        solve_plastic,
        lambda _: (p_tr, q_tr, zero, safe_pc, zero, jnp.asarray(True)),
        None,
    )
    m_final = sqrt3 * (ms + (m2 - ms) * inertial / (i0 + inertial))
    pos_q = q_tr > 0.0
    ratio = jnp.where(pos_q, q_new / jnp.where(pos_q, q_tr, 1.0), 1.0)
    tau = ratio * s_tr - p_new
    corrected = elastic_principal_metric(tau, g, k)
    energy = (q_new * q_new) / (6.0 * g) + (p_new * p_new) / (2.0 * k)
    dissipation = jnp.maximum(
        q_new * jnp.maximum(q_tr - q_new, zero) / (3.0 * g) + p_new * (p_tr - p_new) / k,
        zero,
    )
    yield_res = (q_new / m_final) ** 2 + (p_new + pt) * (p_new - pc_new)
    successful = (
        admitted
        & root_ok
        & (pc_new > 0.0)
        & jnp.isfinite(yield_res)
        & (yield_res <= tol * (scale * scale + 1.0))
    )
    return jnp.stack((tau, corrected)), {
        "scalars": jnp.stack((pc_new, e0)),
        "successful": successful,
        "branch_code": jnp.where(active, 1, 0).astype(jnp.int32),
        "strict_branch": jnp.abs(f_tr) > tol * scale * scale,
        "energy": energy,
        "dissipation": dissipation,
        "yield_residual": yield_res,
        "plastic_multiplier": dlam,
        "inertial_number": inertial,
        "effective_slope": m_final,
        "preconsolidation_pressure": pc_new,
        "mean_pressure": p_new,
        "equivalent_stress": q_new,
    }


@final
class MuIModifiedCamClayMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Rate-dependent ``mu(I)``-Modified Cam-Clay constitutive plan."""

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (8,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {"kind": "mu-i-modified-cam-clay-mpm", "return": "vector-local-root-3"}
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return initialize_metric_state(batch_shape, dtype, scalars=(1.0e5, 0.5))

    @checked
    def initialize_state_from_stress(
        self,
        kirchhoff_stress: ArrayLike,
        parameters: MuIModifiedCamClayParameters,
        /,
        *,
        preconsolidation_pressure: ArrayLike,
        initial_void_ratio: ArrayLike = 0.5,
    ) -> PrestressedMaterialState:
        stress = jnp.asarray(kirchhoff_stress)
        shape = stress.shape[:-2]
        pc = jnp.broadcast_to(
            jnp.asarray(preconsolidation_pressure, dtype=stress.dtype), shape
        )
        e0 = jnp.broadcast_to(jnp.asarray(initial_void_ratio, dtype=stress.dtype), shape)
        scalars = jnp.stack((pc, e0), axis=-1)

        def yield_fn(tau: Array, par: MuIModifiedCamClayParameters, sc: Array) -> Array:
            p = -jnp.trace(tau) / 3.0
            s = tau + p * jnp.eye(3, dtype=tau.dtype)
            q_sq = 1.5 * jnp.sum(s * s)
            m0 = jnp.sqrt(jnp.asarray(3.0, dtype=tau.dtype)) * par.mu_s.astype(tau.dtype)
            return q_sq / (m0 * m0) + (p + par.tensile_cohesion.astype(tau.dtype)) * (
                p - sc[0]
            )

        res = initialize_state_from_stress(stress, parameters, scalars, yield_fn)
        return PrestressedMaterialState(
            res.state, res.admissible & (pc > 0.0) & (e0 >= 0.0), res.yield_value
        )

    def _point(
        self,
        f: Array,
        history: Array,
        rho: Array,
        parameters: MuIModifiedCamClayParameters,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        jac = determinant_small_linear(_SOLVE3, f)
        return evaluate_principal_point(
            f,
            history,
            rho,
            (parameters, dt, jnp.where(jac > 0.0, jac, jnp.ones_like(jac))),
            _mui_mcc_principal,
            function_id="mu-i-mcc-hencky",
            step_size=dt,
            wave_modulus=parameters.bulk_modulus + 4.0 * parameters.shear_modulus / 3.0,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: MuIModifiedCamClayParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("mu(I)-MCC deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (8,):
            raise ValueError("mu(I)-MCC history must have width 8.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        outputs = jax.vmap(lambda f, h, r: self._point(f, h, r, parameters, dt))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 8)),
            density.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (8,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: MuIModifiedCamClayParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, r: Array) -> Array:
            return self._point(f, h, r, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 8)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.diagnostics["tangent_successful"] & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 3. SANISANDMSMPMConstitutivePlan (Objective finite-strain cyclic sand)
# ---------------------------------------------------------------------------


@final
class SANISANDMSParameters(StrictModule, NonTrainableState):
    """Dimensionless/SI parameters for SANISAND-MS cyclic bounding-surface sand."""

    g0: Array
    poisson_ratio: Array
    critical_stress_ratio: Array
    extension_ratio: Array
    csl_intercept: Array
    csl_slope: Array
    csl_exponent: Array
    yield_opening: Array
    hardening_h0: Array
    hardening_ch: Array
    bounding_nb: Array
    dilatancy_a0: Array
    dilatancy_nd: Array
    fabric_zmax: Array
    fabric_cz: Array
    memory_mu0: Array
    memory_zeta: Array
    atmospheric_pressure: Array
    minimum_pressure: Array

    def __init__(
        self,
        *,
        g0: ArrayLike = 125.0,
        poisson_ratio: ArrayLike = 0.05,
        critical_stress_ratio: ArrayLike = 1.25,
        extension_ratio: ArrayLike = 0.712,
        csl_intercept: ArrayLike = 0.934,
        csl_slope: ArrayLike = 0.019,
        csl_exponent: ArrayLike = 0.7,
        yield_opening: ArrayLike = 0.01,
        hardening_h0: ArrayLike = 7.05,
        hardening_ch: ArrayLike = 0.968,
        bounding_nb: ArrayLike = 1.1,
        dilatancy_a0: ArrayLike = 0.704,
        dilatancy_nd: ArrayLike = 3.5,
        fabric_zmax: ArrayLike = 4.0,
        fabric_cz: ArrayLike = 600.0,
        memory_mu0: ArrayLike = 260.0,
        memory_zeta: ArrayLike = 0.0005,
        atmospheric_pressure: ArrayLike = 101325.0,
        minimum_pressure: ArrayLike = 100.0,
    ) -> None:
        vals = tuple(
            _scalar_real(v, name)
            for v, name in (
                (g0, "g0"),
                (poisson_ratio, "poisson_ratio"),
                (critical_stress_ratio, "critical_stress_ratio"),
                (extension_ratio, "extension_ratio"),
                (csl_intercept, "csl_intercept"),
                (csl_slope, "csl_slope"),
                (csl_exponent, "csl_exponent"),
                (yield_opening, "yield_opening"),
                (hardening_h0, "hardening_h0"),
                (hardening_ch, "hardening_ch"),
                (bounding_nb, "bounding_nb"),
                (dilatancy_a0, "dilatancy_a0"),
                (dilatancy_nd, "dilatancy_nd"),
                (fabric_zmax, "fabric_zmax"),
                (fabric_cz, "fabric_cz"),
                (memory_mu0, "memory_mu0"),
                (memory_zeta, "memory_zeta"),
                (atmospheric_pressure, "atmospheric_pressure"),
                (minimum_pressure, "minimum_pressure"),
            )
        )
        vals = _validate_admissible(
            vals,
            (vals[0] <= 0.0)
            | (vals[1] <= -1.0)
            | (vals[1] >= 0.5)
            | (vals[2] <= 0.0)
            | (vals[3] <= 0.5)
            | (vals[3] > 1.0)
            | (vals[5] <= 0.0)
            | (vals[6] <= 0.0)
            | (vals[7] <= 0.0)
            | (vals[8] <= 0.0)
            | (vals[9] <= 0.0)
            | (vals[10] < 0.0)
            | (vals[11] < 0.0)
            | (vals[12] < 0.0)
            | (vals[13] < 0.0)
            | (vals[14] < 0.0)
            | (vals[15] < 0.0)
            | (vals[16] < 0.0)
            | (vals[17] <= 0.0)
            | (vals[18] <= 0.0),
            "SANISAND-MS parameters are inadmissible.",
        )
        (
            self.g0,
            self.poisson_ratio,
            self.critical_stress_ratio,
            self.extension_ratio,
            self.csl_intercept,
            self.csl_slope,
            self.csl_exponent,
            self.yield_opening,
            self.hardening_h0,
            self.hardening_ch,
            self.bounding_nb,
            self.dilatancy_a0,
            self.dilatancy_nd,
            self.fabric_zmax,
            self.fabric_cz,
            self.memory_mu0,
            self.memory_zeta,
            self.atmospheric_pressure,
            self.minimum_pressure,
        ) = vals


def _sanisand_moduli(
    pressure: Array, void_ratio: Array, par: SANISANDMSParameters
) -> tuple[Array, Array]:
    dtype = pressure.dtype
    p_atm = par.atmospheric_pressure.astype(dtype)
    p_safe = jnp.maximum(pressure, par.minimum_pressure.astype(dtype))
    e_safe = jnp.clip(void_ratio, 0.1, 2.5)
    g = (
        par.g0.astype(dtype)
        * p_atm
        * ((2.97 - e_safe) ** 2 / (1.0 + e_safe))
        * jnp.sqrt(p_safe / p_atm)
    )
    nu = par.poisson_ratio.astype(dtype)
    k = 2.0 * g * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
    return g, k


def _sanisand_lode_g(normal: Array, extension_ratio: Array) -> Array:
    """Smooth Lode interpolation ``g(theta, c)`` from unit traceless tensor ``n``."""
    dtype = normal.dtype
    # Note: compression-positive deviator uses -normal for TC => cos(3 theta) = +1.
    n_comp = -normal
    n3_trace = jnp.trace(n_comp @ n_comp @ n_comp)
    cos3theta = jnp.clip(jnp.sqrt(jnp.asarray(6.0, dtype=dtype)) * n3_trace, -1.0, 1.0)
    return (
        2.0
        * extension_ratio
        / ((1.0 + extension_ratio) - (1.0 - extension_ratio) * cos3theta)
    )


def _sanisand_substep(
    carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    deps: Array,
    par: SANISANDMSParameters,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    sigma, alpha, fabric_z, alpha_m, m_m, e_void, eps_q_p, dissipation = carry
    dtype = sigma.dtype
    identity = jnp.eye(3, dtype=dtype)
    sqrt23 = jnp.sqrt(jnp.asarray(2.0 / 3.0, dtype=dtype))
    p_atm = par.atmospheric_pressure.astype(dtype)
    p_min = par.minimum_pressure.astype(dtype)
    m_yield = par.yield_opening.astype(dtype)

    p_old = -jnp.trace(sigma) / 3.0
    g, k = _sanisand_moduli(p_old, e_void, par)
    d_vol = jnp.trace(deps)
    d_dev = deps - (d_vol / 3.0) * identity
    sigma_tr = sigma + 2.0 * g * d_dev + k * d_vol * identity
    e_next = jnp.maximum(e_void + (1.0 + e_void) * d_vol, 0.05)

    p_tr = jnp.maximum(-jnp.trace(sigma_tr) / 3.0, p_min)
    s_tr = sigma_tr + p_tr * identity
    r_tr = s_tr / p_tr
    diff = r_tr - alpha
    diff_sq = jnp.sum(diff * diff)
    pos_diff = diff_sq > 1.0e-30
    diff_norm = jnp.where(pos_diff, jnp.sqrt(jnp.where(pos_diff, diff_sq, 1.0)), 0.0)
    f_tr = diff_norm - sqrt23 * m_yield
    yielding = f_tr > 0.0

    safe_norm = jnp.where(pos_diff, diff_norm, 1.0)
    n_dir = jnp.where(pos_diff, diff / safe_norm, jnp.zeros_like(diff))
    g_theta = _sanisand_lode_g(n_dir, par.extension_ratio.astype(dtype))

    e_c = par.csl_intercept.astype(dtype) - par.csl_slope.astype(dtype) * (
        (p_tr / p_atm) ** par.csl_exponent.astype(dtype)
    )
    psi = e_next - e_c
    m_cs = par.critical_stress_ratio.astype(dtype)
    m_b = m_cs * jnp.exp(jnp.clip(-par.bounding_nb.astype(dtype) * psi, -10.0, 10.0))
    m_d = m_cs * jnp.exp(jnp.clip(par.dilatancy_nd.astype(dtype) * psi, -10.0, 10.0))

    alpha_b = sqrt23 * jnp.maximum(g_theta * m_b - m_yield, 0.0) * n_dir
    alpha_d = sqrt23 * jnp.maximum(g_theta * m_d - m_yield, 0.0) * n_dir

    # Memory surface distance enhancement (Liu, Pisano, Di Prisco 2019).
    alpha_m_img = alpha_m + sqrt23 * m_m * n_dir
    b_m = jnp.maximum(jnp.sum((alpha_m_img - alpha) * n_dir), 0.0)
    b_ref = jnp.maximum(jnp.sum((alpha_b - alpha) * n_dir), 1.0e-6)
    b_norm = jnp.minimum(b_m / b_ref, 2.0)
    mem_factor = jnp.exp(
        jnp.clip(
            par.memory_mu0.astype(dtype)
            * jnp.sqrt(p_tr / p_atm)
            * (b_norm * b_norm)
            * 1.0e-2,
            0.0,
            6.0,
        )
    )
    h_base = (
        par.hardening_h0.astype(dtype)
        * (1.0 - par.hardening_ch.astype(dtype) * e_next)
        * (g / p_tr)
        * mem_factor
    )
    b_tensor = alpha_b - alpha
    kp = (2.0 / 3.0) * p_tr * h_base * jnp.maximum(jnp.sum(b_tensor * n_dir), 1.0e-4)

    # Dilatancy with fabric-dilatancy tensor z (contractive D > 0 reduces p under undrained).
    z_dot_n = jnp.maximum(jnp.sum(fabric_z * n_dir), 0.0)
    dilatancy = (
        par.dilatancy_a0.astype(dtype)
        * (1.0 + z_dot_n)
        * jnp.sum((alpha_d - alpha) * n_dir)
    )

    r_dot_n = jnp.sum(alpha * n_dir) + sqrt23 * m_yield
    denom = 2.0 * g + kp - k * dilatancy * r_dot_n
    safe_denom = jnp.maximum(denom, 1.0e-6 * g)
    dlam = jnp.where(yielding, jnp.maximum(p_tr * f_tr / safe_denom, 0.0), 0.0)
    # Limit single substep deviatoric return to prevent stress overshoot.
    dlam = jnp.minimum(dlam, jnp.where(yielding, p_tr * f_tr / (2.0 * g), 0.0))

    # Plastic strain increment: dev = dlam * n_dir, vol (tension-pos) = -dlam * D.
    d_eps_v_p_comp = dlam * dilatancy
    p_new = jnp.maximum(p_tr - k * d_eps_v_p_comp, p_min)
    s_new = s_tr - 2.0 * g * dlam * n_dir
    sigma_new = jnp.where(yielding, s_new - p_new * identity, sigma_tr)

    # Exponential relaxation toward alpha_b prevents overshoot on load reversal,
    # followed by projection onto the bounding surface ||alpha|| <= r_b(theta).
    rate_alpha = jnp.maximum((2.0 / 3.0) * dlam * h_base, 0.0)
    alpha_cand = alpha + (-jnp.expm1(-rate_alpha)) * b_tensor
    cand_sq = jnp.sum(alpha_cand * alpha_cand)
    cand_pos = cand_sq > 1.0e-30
    cand_norm = jnp.where(cand_pos, jnp.sqrt(jnp.where(cand_pos, cand_sq, 1.0)), 0.0)
    cand_dir = jnp.where(
        cand_pos,
        alpha_cand / jnp.where(cand_pos, cand_norm, 1.0),
        jnp.zeros_like(alpha_cand),
    )
    g_cand = _sanisand_lode_g(cand_dir, par.extension_ratio.astype(dtype))
    r_b_cand = sqrt23 * jnp.maximum(g_cand * m_b - m_yield, 0.0)
    alpha_bounded = jnp.where(
        cand_pos & (cand_norm > r_b_cand),
        r_b_cand * cand_dir,
        alpha_cand,
    )
    alpha_new = jnp.where(yielding, alpha_bounded, alpha)

    # Fabric-dilatancy update activates on dilative plastic volume strain (D < 0).
    dilative_vol = jnp.maximum(-d_eps_v_p_comp, 0.0)
    fabric_rate = par.fabric_cz.astype(dtype) * dilative_vol
    fabric_cand = fabric_z + (-jnp.expm1(-fabric_rate)) * (
        -par.fabric_zmax.astype(dtype) * n_dir - fabric_z
    )
    fabric_new = jnp.where(yielding, fabric_cand, fabric_z)

    # Memory surface evolution: expands to contain alpha, contracts under dilation.
    m_contracted = jnp.maximum(
        m_m * jnp.exp(-par.memory_zeta.astype(dtype) * dilative_vol * 1.0e3),
        m_yield,
    )
    rel_m = alpha_new - alpha_m
    rel_m_sq = jnp.sum(rel_m * rel_m)
    rel_m_pos = rel_m_sq > 1.0e-30
    rel_m_norm = jnp.where(rel_m_pos, jnp.sqrt(jnp.where(rel_m_pos, rel_m_sq, 1.0)), 0.0)
    exceeds_mem = rel_m_pos & (rel_m_norm > sqrt23 * m_contracted)
    m_expanded = jnp.where(exceeds_mem, rel_m_norm / sqrt23, m_contracted)
    safe_rel_m_norm = jnp.where(rel_m_pos, rel_m_norm, 1.0)
    alpha_m_new = jnp.where(
        exceeds_mem,
        alpha_m + 0.25 * (rel_m - (sqrt23 * m_contracted / safe_rel_m_norm) * rel_m),
        alpha_m,
    )

    eps_q_new = eps_q_p + sqrt23 * dlam
    d_work = jnp.maximum(jnp.sum(s_new * (dlam * n_dir)) + p_new * d_eps_v_p_comp, 0.0)
    return (
        sigma_new,
        alpha_new,
        fabric_new,
        alpha_m_new,
        m_expanded,
        e_next,
        eps_q_new,
        dissipation + jnp.where(yielding, d_work, 0.0),
    )


@final
class SANISANDMSMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Objective finite-strain Hencky SANISAND-MS cyclic plasticity for liquefiable sand.

    History vector (width 37):
      - ``0:6``: packed Cauchy/Kirchhoff stress ``sigma``
      - ``6:12``: packed back-stress ratio ``alpha``
      - ``12:18``: packed fabric-dilatancy tensor ``z``
      - ``18:24``: packed memory surface center ``alpha_M``
      - ``24``: memory surface size ``m_M``
      - ``25``: void ratio ``e``
      - ``26:35``: previous deformation gradient ``F_prev``
      - ``35``: accumulated plastic shear strain ``eps_q_p``
      - ``36``: reference initial mean pressure ``p_init``
    """

    substeps: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, substeps: int = 8) -> None:
        steps = int(substeps)
        if steps <= 0:
            raise ValueError("SANISAND-MS substeps must be positive.")
        self.substeps = steps
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (37,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=False,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sanisand-ms-mpm",
                "kinematics": "objective-corotated-hencky",
                "substeps": steps,
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        p0 = 1.0e5
        sigma = -p0 * jnp.eye(3, dtype=dtype)
        zeros6 = jnp.zeros((6,), dtype=dtype)
        eye9 = jnp.eye(3, dtype=dtype).reshape((9,))
        initial = jnp.concatenate(
            (
                pack_metric(sigma),
                zeros6,
                zeros6,
                zeros6,
                jnp.asarray((0.01, 0.85), dtype=dtype),
                eye9,
                jnp.asarray((0.0, p0), dtype=dtype),
            )
        )
        return jnp.broadcast_to(initial, tuple(batch_shape) + (37,))

    @checked
    def initialize_state_from_stress(
        self,
        kirchhoff_stress: ArrayLike,
        parameters: SANISANDMSParameters,
        /,
        *,
        initial_void_ratio: ArrayLike = 0.85,
        initial_memory_size: ArrayLike | None = None,
    ) -> PrestressedMaterialState:
        stress = jnp.asarray(kirchhoff_stress)
        if stress.shape[-2:] != (3, 3):
            raise ValueError("SANISAND-MS stress must end in 3x3.")
        dtype = stress.dtype
        shape = stress.shape[:-2]
        p = -jnp.trace(stress, axis1=-2, axis2=-1) / 3.0
        identity = jnp.broadcast_to(jnp.eye(3, dtype=dtype), stress.shape)
        s = stress + p[..., None, None] * identity
        safe_p = jnp.where(p > 0.0, p, jnp.ones_like(p))
        alpha0 = s / safe_p[..., None, None]
        zeros6 = jnp.zeros(shape + (6,), dtype=dtype)
        m_val = (
            parameters.yield_opening.astype(dtype)
            if initial_memory_size is None
            else jnp.asarray(initial_memory_size, dtype=dtype)
        )
        m_arr = jnp.broadcast_to(m_val, shape)
        e_arr = jnp.broadcast_to(jnp.asarray(initial_void_ratio, dtype=dtype), shape)
        eye9 = jnp.broadcast_to(jnp.eye(3, dtype=dtype).reshape((9,)), shape + (9,))
        state = jnp.concatenate(
            (
                pack_metric(stress),
                pack_metric(alpha0),
                zeros6,
                pack_metric(alpha0),
                m_arr[..., None],
                e_arr[..., None],
                eye9,
                jnp.zeros(shape + (1,), dtype=dtype),
                p[..., None],
            ),
            axis=-1,
        )
        symmetric = jnp.all(stress == jnp.swapaxes(stress, -1, -2), axis=(-2, -1))
        admissible = (
            symmetric
            & (p > 0.0)
            & (e_arr > 0.0)
            & (m_arr >= parameters.yield_opening.astype(dtype))
            & jnp.all(jnp.isfinite(state), axis=-1)
        )
        return PrestressedMaterialState(state, admissible, jnp.zeros(shape, dtype=dtype))

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: SANISANDMSParameters,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        dtype = deformation.dtype
        identity = jnp.eye(3, dtype=dtype)
        sigma_old = unpack_metric(history[0:6])
        alpha_old = unpack_metric(history[6:12])
        fabric_old = unpack_metric(history[12:18])
        alpha_m_old = unpack_metric(history[18:24])
        m_m_old = history[24]
        e_old = history[25]
        f_prev = history[26:35].reshape((3, 3))
        eps_q_old = history[35]
        p_init = history[36]

        kin = solve_small_linear(_SOLVE3, deformation, jnp.zeros_like(deformation))
        rel_solve = solve_small_linear(_SOLVE3, f_prev.T, deformation.T)
        df = rel_solve.value.T
        polar = polar_rotation3(jnp.where(rel_solve.successful, df, identity))
        rot = jnp.where(polar.successful, polar.value, identity)
        log_b = hermitian_log(
            jnp.where(rel_solve.successful, df @ df.T, identity), tolerance=0.0
        )
        deps_total = 0.5 * log_b.value

        # Objective corotation of all tensor internal variables by incremental rotation R.
        sigma_rot = rot @ sigma_old @ rot.T
        alpha_rot = rot @ alpha_old @ rot.T
        fabric_rot = rot @ fabric_old @ rot.T
        alpha_m_rot = rot @ alpha_m_old @ rot.T

        deps_sub = deps_total / float(self.substeps)
        init_carry = (
            sigma_rot,
            alpha_rot,
            fabric_rot,
            alpha_m_rot,
            m_m_old,
            e_old,
            eps_q_old,
            jnp.zeros((), dtype=dtype),
        )
        final_carry = jax.lax.fori_loop(
            0,
            self.substeps,
            lambda _, c: _sanisand_substep(c, deps_sub, parameters),
            init_carry,
        )
        (
            sigma_new,
            alpha_new,
            fabric_new,
            alpha_m_new,
            m_m_new,
            e_new,
            eps_q_new,
            dissipation,
        ) = final_carry

        jac = jnp.where(kin.successful & (kin.determinant > 0.0), kin.determinant, 1.0)
        tau = jac * sigma_new
        stress_solve = solve_small_linear(_SOLVE3, deformation, tau.T)
        p_new = -jnp.trace(sigma_new) / 3.0
        g_cur, k_cur = _sanisand_moduli(p_new, e_new, parameters)
        wave_mod = k_cur + (4.0 / 3.0) * g_cur
        speed = jnp.sqrt(wave_mod / jnp.where(density > 0.0, density, 1.0))
        excess_pore_ratio = 1.0 - p_new / jnp.where(p_init > 0.0, p_init, 1.0)

        next_state = jnp.concatenate(
            (
                pack_metric(sigma_new),
                pack_metric(alpha_new),
                pack_metric(fabric_new),
                pack_metric(alpha_m_new),
                jnp.stack((m_m_new, e_new)),
                deformation.reshape((9,)),
                jnp.stack((eps_q_new, p_init)),
            )
        )
        valid = (
            kin.successful
            & (kin.determinant > 0.0)
            & rel_solve.successful
            & (rel_solve.determinant > 0.0)
            & polar.successful
            & log_b.valid
            & stress_solve.successful
            & (density > 0.0)
            & jnp.all(jnp.isfinite(next_state))
            & jnp.all(jnp.isfinite(stress_solve.value))
            & jnp.isfinite(speed)
        )
        branch = jnp.where(eps_q_new > eps_q_old, 1, 0).astype(jnp.int32)
        diagnostics = {
            "mean_pressure": p_new,
            "void_ratio": e_new,
            "memory_surface_size": m_m_new,
            "plastic_shear_strain": eps_q_new,
            "excess_pore_pressure_ratio": excess_pore_ratio,
            "fabric_norm": _safe_sqrt(jnp.sum(fabric_new * fabric_new)),
            "shear_modulus": g_cur,
        }
        return (
            jnp.where(valid, stress_solve.value.T, jnp.zeros((3, 3), dtype=dtype)),
            jnp.where(valid, next_state, history),
            jnp.zeros((), dtype=dtype),
            jnp.where(valid, speed, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, jac * dissipation, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, branch, -1).astype(jnp.int32),
            valid,
            diagnostics,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: SANISANDMSParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time, step_size
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("SANISAND-MS deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (37,):
            raise ValueError("SANISAND-MS history must have width 37.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        outputs = jax.vmap(lambda f, h, r: self._point(f, h, r, parameters))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 37)),
            density.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (37,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: SANISANDMSParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )

        def point_stress(f: Array, h: Array, r: Array) -> Array:
            return self._point(f, h, r, parameters)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 37)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 4. StateDependentGeotechMPMConstitutivePlan (C^2 Abbo-Sloan / Willam-Warnke)
# ---------------------------------------------------------------------------


def _mc_lode_raw(c3: Array, sin_phi: Array) -> Array:
    """Normalized Mohr-Coulomb Lode function on interior ``|c3| < 1``."""
    dtype = c3.dtype
    sqrt3 = jnp.sqrt(jnp.asarray(3.0, dtype=dtype))
    theta = jnp.arcsin(jnp.clip(c3, -0.9999, 0.9999)) / 3.0
    k_val = jnp.cos(theta) - (sin_phi / sqrt3) * jnp.sin(theta)
    k_tc = (3.0 - sin_phi) / (2.0 * sqrt3)
    return k_tc / k_val


def _willam_warnke_raw(c3: Array, e_ecc: Array) -> Array:
    """Willam-Warnke elliptic Lode function on ``|c3| <= 1`` with ``g(+1)=1, g(-1)=e``."""
    neg_c3 = jnp.clip(-c3, -1.0, 1.0)
    interior = jnp.abs(neg_c3) < 1.0
    safe_u = jnp.where(interior, neg_c3, jnp.zeros_like(neg_c3))
    theta_w = jnp.where(
        interior,
        jnp.arccos(safe_u) / 3.0,
        jnp.where(
            neg_c3 >= 0.0,
            jnp.zeros_like(neg_c3),
            jnp.asarray(pi / 3.0, dtype=c3.dtype),
        ),
    )
    ct = jnp.cos(theta_w)
    one_m_e2 = 1.0 - e_ecc * e_ecc
    a_term = 4.0 * one_m_e2 * ct * ct
    rad = jnp.maximum(a_term + 5.0 * e_ecc * e_ecc - 4.0 * e_ecc, 1.0e-12)
    num = 2.0 * one_m_e2 * ct + (2.0 * e_ecc - 1.0) * jnp.sqrt(rad)
    den = a_term + (1.0 - 2.0 * e_ecc) ** 2
    return num / den


def _precompute_c2_lode_caps(
    sin_phi: Array,
    formulation: LodeAngleFormulation,
    transition_c3: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Precompute ``C^2`` corner-cap Taylor jets once per stress state."""
    dtype = sin_phi.dtype
    e_ecc = jnp.clip((3.0 - sin_phi) / (3.0 + sin_phi), 0.55, 1.0)
    match formulation:
        case "abbo-sloan":
            s_t = transition_c3

            def base_fn(u: Array) -> Array:
                return _mc_lode_raw(u, sin_phi)
        case "willam-warnke":
            s_t = jnp.minimum(transition_c3, jnp.asarray(0.98, dtype=dtype))

            def base_fn(u: Array) -> Array:
                return _willam_warnke_raw(u, e_ecc)
        case _:
            assert_never(formulation)

    d1_fn = jax.grad(base_fn)
    d2_fn = jax.grad(d1_fn)
    g_pos = base_fn(s_t)
    dg_pos = d1_fn(s_t)
    d2g_pos = d2_fn(s_t)
    g_neg = base_fn(-s_t)
    dg_neg = d1_fn(-s_t)
    d2g_neg = d2_fn(-s_t)
    zero = jnp.zeros_like(s_t)
    match formulation:
        case "abbo-sloan":
            c3_pos = zero
            c3_neg = zero
        case "willam-warnke":
            # Willam-Warnke is already smooth at c3 = +/-1 with exact corner values
            # g(+1) = 1 and g(-1) = e_ecc; match both endpoints with a C^2 cubic cap.
            h = 1.0 - s_t
            h3 = h * h * h
            c3_pos = (1.0 - (g_pos + dg_pos * h + 0.5 * d2g_pos * h * h)) / h3
            c3_neg = (e_ecc - (g_neg - dg_neg * h + 0.5 * d2g_neg * h * h)) / (-h3)
        case _:
            assert_never(formulation)
    return (
        s_t,
        e_ecc,
        g_pos,
        dg_pos,
        d2g_pos,
        c3_pos,
        g_neg,
        dg_neg,
        d2g_neg,
        c3_neg,
    )


def _eval_c2_lode(
    c3: Array,
    sin_phi: Array,
    formulation: LodeAngleFormulation,
    caps: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array],
) -> Array:
    """Evaluate precomputed ``C^2`` Lode-angle function with zero inner AD."""
    (
        s_t,
        e_ecc,
        g_pos,
        dg_pos,
        d2g_pos,
        c3_pos,
        g_neg,
        dg_neg,
        d2g_neg,
        c3_neg,
    ) = caps
    c3_int = jnp.clip(c3, -s_t, s_t)
    match formulation:
        case "abbo-sloan":
            interior = _mc_lode_raw(c3_int, sin_phi)
        case "willam-warnke":
            interior = _willam_warnke_raw(c3_int, e_ecc)
        case _:
            assert_never(formulation)
    dx_pos = c3 - s_t
    upper = (
        g_pos
        + dg_pos * dx_pos
        + 0.5 * d2g_pos * dx_pos * dx_pos
        + c3_pos * dx_pos * dx_pos * dx_pos
    )
    dx_neg = c3 + s_t
    lower = (
        g_neg
        + dg_neg * dx_neg
        + 0.5 * d2g_neg * dx_neg * dx_neg
        + c3_neg * dx_neg * dx_neg * dx_neg
    )
    return jnp.where(c3 > s_t, upper, jnp.where(c3 < -s_t, lower, interior))


def _principal_c3(deviator: Array, q: Array) -> Array:
    """Smooth Lode cosine ``c3 = -(3 sqrt(3)/2) J_3 / J_2^(3/2)``."""
    dtype = deviator.dtype
    j2 = (q * q) / 3.0
    j3 = deviator[0] * deviator[1] * deviator[2]
    pos = j2 > 1.0e-30
    safe_j2 = jnp.where(pos, j2, jnp.ones_like(j2))
    raw = (
        -1.5
        * jnp.sqrt(jnp.asarray(3.0, dtype=dtype))
        * j3
        / (safe_j2 * jnp.sqrt(safe_j2))
    )
    # Do not clamp at +/-1.0: triaxial corners satisfy |raw| == 1 with
    # zero first derivative and nonzero second derivative, so a hard clip
    # at +/-1 corrupts the Hessian of the C^2 Lode cap inside the tangent.
    return jnp.where(pos, raw, jnp.zeros_like(q))


@final
class StateDependentGeotechParameters(StrictModule, NonTrainableState):
    """Void-ratio state-parameter dependent geotechnical parameters."""

    shear_modulus: Array
    bulk_modulus: Array
    critical_state_slope: Array
    cohesion: Array
    csl_intercept: Array
    csl_slope: Array
    csl_reference_pressure: Array
    peak_state_exponent: Array
    dilatancy_state_exponent: Array
    transition_lode_angle_rad: Array
    minimum_pressure: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        critical_state_slope: ArrayLike,
        *,
        cohesion: ArrayLike = 0.0,
        csl_intercept: ArrayLike = 0.9,
        csl_slope: ArrayLike = 0.05,
        csl_reference_pressure: ArrayLike = 1.0e5,
        peak_state_exponent: ArrayLike = 1.2,
        dilatancy_state_exponent: ArrayLike = 2.0,
        transition_lode_angle_rad: ArrayLike = 25.0 * pi / 180.0,
        minimum_pressure: ArrayLike = 100.0,
    ) -> None:
        vals = tuple(
            _scalar_real(v, name)
            for v, name in (
                (shear_modulus, "shear_modulus"),
                (bulk_modulus, "bulk_modulus"),
                (critical_state_slope, "critical_state_slope"),
                (cohesion, "cohesion"),
                (csl_intercept, "csl_intercept"),
                (csl_slope, "csl_slope"),
                (csl_reference_pressure, "csl_reference_pressure"),
                (peak_state_exponent, "peak_state_exponent"),
                (dilatancy_state_exponent, "dilatancy_state_exponent"),
                (transition_lode_angle_rad, "transition_lode_angle_rad"),
                (minimum_pressure, "minimum_pressure"),
            )
        )
        vals = _validate_admissible(
            vals,
            (vals[0] <= 0.0)
            | (vals[1] <= 0.0)
            | (vals[2] <= 0.0)
            | (vals[2] >= 2.8)
            | (vals[3] < 0.0)
            | (vals[5] <= 0.0)
            | (vals[6] <= 0.0)
            | (vals[7] < 0.0)
            | (vals[8] < 0.0)
            | (vals[9] <= 0.0)
            | (vals[9] >= pi / 6.0)
            | (vals[10] <= 0.0),
            "State-dependent geotech parameters are inadmissible.",
        )
        (
            self.shear_modulus,
            self.bulk_modulus,
            self.critical_state_slope,
            self.cohesion,
            self.csl_intercept,
            self.csl_slope,
            self.csl_reference_pressure,
            self.peak_state_exponent,
            self.dilatancy_state_exponent,
            self.transition_lode_angle_rad,
            self.minimum_pressure,
        ) = vals


def _state_dep_principal_for(
    lode_formulation: LodeAngleFormulation,
    eigenvalues: Array,
    data: tuple[tuple[StateDependentGeotechParameters, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    (par, jac), scalars = data
    dtype = eigenvalues.dtype
    g = par.shear_modulus.astype(dtype)
    k = par.bulk_modulus.astype(dtype)
    m_c = par.critical_state_slope.astype(dtype)
    coh = par.cohesion.astype(dtype)
    e0 = scalars[0]
    alpha_p = scalars[1]
    e_cur = (1.0 + e0) * jac - 1.0
    _, tau_tr, p_tr, q_tr, s_tr = principal_trial(eigenvalues, g, k)

    p_ref = par.csl_reference_pressure.astype(dtype)
    p_min = par.minimum_pressure.astype(dtype)
    p_for_csl = jnp.maximum(p_tr, p_min)
    e_c = par.csl_intercept.astype(dtype) - par.csl_slope.astype(dtype) * jnp.log(
        p_for_csl / p_ref
    )
    psi = e_cur - e_c
    m_p = m_c * jnp.exp(jnp.clip(-par.peak_state_exponent.astype(dtype) * psi, -3.0, 3.0))
    m_d = m_c * jnp.exp(
        jnp.clip(par.dilatancy_state_exponent.astype(dtype) * psi, -3.0, 3.0)
    )
    sin_phi_p = jnp.clip(3.0 * m_p / (6.0 + m_p), 0.0, 0.95)
    sin_phi_d = jnp.clip(3.0 * m_d / (6.0 + m_d), 0.0, 0.95)
    s_t = jnp.sin(3.0 * par.transition_lode_angle_rad.astype(dtype))
    caps_y = _precompute_c2_lode_caps(sin_phi_p, lode_formulation, s_t)
    caps_d = _precompute_c2_lode_caps(sin_phi_d, lode_formulation, s_t)
    zero = jnp.zeros_like(p_tr)

    def _invariants_smooth(tau: Array) -> tuple[Array, Array, Array]:
        p = -jnp.mean(tau)
        dev = tau + p
        sq_q = 1.5 * jnp.sum(dev * dev)
        eps_q = jnp.asarray(1.0e-20, dtype=dtype) * (g * g)
        q_reg = jnp.sqrt(sq_q + eps_q)
        c3 = _principal_c3(dev, q_reg)
        return p, q_reg, c3

    def yield_fn(tau: Array) -> Array:
        p, q_reg, c3 = _invariants_smooth(tau)
        g_y = _eval_c2_lode(c3, sin_phi_p, lode_formulation, caps_y)
        return q_reg / g_y - m_p * p - coh

    def potential_fn(tau: Array) -> Array:
        p, q_reg, c3 = _invariants_smooth(tau)
        g_d = _eval_c2_lode(c3, sin_phi_d, lode_formulation, caps_d)
        # Non-associative dilation: dG/dp = -(M_d - q/(p g_d)) ~ -M_d + ...
        return q_reg / g_d - (m_p - m_d) * p

    f_tr = yield_fn(tau_tr)
    scale = jnp.maximum(g, jnp.maximum(jnp.max(jnp.abs(tau_tr)), coh + 1.0))
    tol = jnp.maximum(1.0e-10, 64.0 * jnp.finfo(dtype).eps)
    eps_q_val = jnp.asarray(1.0e-20, dtype=dtype) * (g * g)
    g_y_0 = _eval_c2_lode(zero, sin_phi_p, lode_formulation, caps_y)
    p_apex = (jnp.sqrt(eps_q_val) / g_y_0 - coh) / m_p
    tau_apex = jnp.full_like(tau_tr, -p_apex)
    dlam_apex = jnp.maximum(
        jnp.maximum(p_apex - p_tr, zero) / (k * m_p),
        q_tr / (3.0 * g),
    )

    _, q_reg_tr, c3_tr = _invariants_smooth(tau_tr)
    del q_reg_tr
    g_d_tr = _eval_c2_lode(c3_tr, sin_phi_d, lode_formulation, caps_d)
    # Pressure at complete deviatoric unloading (q -> 0) along non-associative flow.
    p_at_q0 = p_tr + k * (m_p - m_d) * (q_tr * g_d_tr / (3.0 * g))

    violates = f_tr > tol * scale
    pure_apex = violates & ((q_tr <= 1.0e-12 * scale) | (p_at_q0 <= p_apex))
    smooth_cand = violates & ~pure_apex
    elasticity = 2.0 * g * jnp.eye(3, dtype=dtype) + (k - 2.0 * g / 3.0) * jnp.ones(
        (3, 3), dtype=dtype
    )

    def solve_plastic(_: None) -> tuple[Array, Array, Array]:
        root_plan = VectorLocalRootPlan(
            4,
            maximum_steps=_STATE_DEP_ROOT.maximum_steps,
            tolerance=max(_STATE_DEP_ROOT.tolerance, 64.0 * float(jnp.finfo(dtype).eps)),
            plan_id="state-dependent-geotech-return",
        )
        grad_pot = jax.grad(potential_fn)

        def residual(x: Array) -> Array:
            tau = x[:3] * scale
            dlam = x[3] * (scale / g)
            flow = grad_pot(tau)
            r_stress = (tau - tau_tr + dlam * (elasticity @ flow)) / scale
            r_yield = yield_fn(tau) / scale
            return jnp.concatenate((r_stress, r_yield[None]))

        dlam_init = jnp.maximum(f_tr, zero) / (3.0 * g + k * m_p * jnp.abs(m_p - m_d))
        guess = jax.lax.stop_gradient(
            jnp.concatenate((tau_tr / scale, (dlam_init * g / scale)[None]))
        )
        sol, ev = root_plan.solve_with_diagnostics(residual, guess)
        tau_sol = sol[:3] * scale
        dlam_sol = sol[3] * (scale / g)
        dev_sol = tau_sol - jnp.mean(tau_sol)
        sol_ok = (
            ev.converged
            & ev.finite
            & (sol[3] >= -tol)
            & (jnp.sum(s_tr * dev_sol) >= -tol * scale * scale)
        )
        return tau_sol, jnp.maximum(dlam_sol, zero), sol_ok

    tau_cone, dlam_cone, cone_ok = domain_cond(
        smooth_cand,
        solve_plastic,
        lambda _: (tau_tr, zero, jnp.asarray(True)),
        None,
    )
    use_apex = pure_apex | (
        smooth_cand
        & (~cone_ok | (yield_fn(tau_cone) > tol * scale))
        & (p_at_q0 <= p_apex + tol * scale)
    )
    tau_new = jnp.where(use_apex, tau_apex, tau_cone)
    dlam = jnp.where(use_apex, dlam_apex, dlam_cone)
    root_ok = jnp.where(use_apex, jnp.asarray(True), cone_ok)
    branch = jnp.where(use_apex, 2, jnp.where(smooth_cand, 1, 0)).astype(jnp.int32)
    corrected = elastic_principal_metric(tau_new, g, k)
    mean = jnp.mean(tau_new)
    energy = jnp.sum((tau_new - mean) ** 2) / (4.0 * g) + mean * mean / (2.0 * k)
    d_eps_p = (tau_tr - tau_new - jnp.mean(tau_tr - tau_new)) / (2.0 * g) + jnp.mean(
        tau_tr - tau_new
    ) / (3.0 * k)
    dissipation = jnp.maximum(jnp.sum(tau_new * d_eps_p), zero)
    y_res = yield_fn(tau_new)
    successful = (
        (e0 >= 0.0) & (jac > 0.0) & root_ok & jnp.isfinite(y_res) & (y_res <= tol * scale)
    )
    return jnp.stack((tau_new, corrected)), {
        "scalars": jnp.stack((e0, alpha_p + dlam)),
        "successful": successful,
        "branch_code": branch,
        "strict_branch": (jnp.abs(f_tr) > tol * scale)
        & (~violates | (jnp.abs(p_at_q0 - p_apex) > 1.0e-10 * scale)),
        "energy": energy,
        "dissipation": dissipation,
        "yield_residual": y_res,
        "plastic_multiplier": dlam,
        "state_parameter": psi,
        "peak_slope": m_p,
        "dilatancy_slope": m_d,
        "void_ratio": e_cur,
    }


def _state_dep_abbo_sloan(
    eigenvalues: Array,
    data: tuple[tuple[StateDependentGeotechParameters, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    return _state_dep_principal_for("abbo-sloan", eigenvalues, data)


def _state_dep_willam_warnke(
    eigenvalues: Array,
    data: tuple[tuple[StateDependentGeotechParameters, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    return _state_dep_principal_for("willam-warnke", eigenvalues, data)


@final
class StateDependentGeotechMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """State-parameter dependent geotech plan with ``C^2`` rounded Lode-angle potential."""

    lode_formulation: LodeAngleFormulation = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, lode_formulation: LodeAngleFormulation = "abbo-sloan") -> None:
        form = parse(lode_formulation, LodeAngleFormulation, "lode_formulation")
        self.lode_formulation = form
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (8,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {"kind": "state-dependent-geotech-mpm", "lode_formulation": form}
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return initialize_metric_state(batch_shape, dtype, scalars=(0.7, 0.0))

    def _point(
        self,
        f: Array,
        history: Array,
        rho: Array,
        parameters: StateDependentGeotechParameters,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        jac = determinant_small_linear(_SOLVE3, f)
        match self.lode_formulation:
            case "abbo-sloan":
                fn = _state_dep_abbo_sloan
                fid = "state-dep-abbo-sloan"
            case "willam-warnke":
                fn = _state_dep_willam_warnke
                fid = "state-dep-willam-warnke"
            case _:
                assert_never(self.lode_formulation)
        return evaluate_principal_point(
            f,
            history,
            rho,
            (parameters, jnp.where(jac > 0.0, jac, jnp.ones_like(jac))),
            fn,
            function_id=fid,
            step_size=dt,
            wave_modulus=parameters.bulk_modulus + 4.0 * parameters.shear_modulus / 3.0,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StateDependentGeotechParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("State-dependent geotech deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (8,):
            raise ValueError("State-dependent geotech history must have width 8.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        outputs = jax.vmap(lambda f, h, r: self._point(f, h, r, parameters, dt))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 8)),
            density.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (8,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StateDependentGeotechParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, r: Array) -> Array:
            return self._point(f, h, r, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 8)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = (
            response.successful
            & response.diagnostics["tangent_successful"]
            & jnp.all(jnp.isfinite(tangent), axis=(-4, -3, -2, -1))
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 5. StructuredSubloadingMCCMPMConstitutivePlan
# ---------------------------------------------------------------------------


@final
class StructuredSubloadingMCCParameters(StrictModule, NonTrainableState):
    """Parameters for Structured/Subloading Modified Cam-Clay."""

    shear_modulus: Array
    bulk_modulus: Array
    critical_state_slope: Array
    compression_ratio: Array
    structure_degradation_rate: Array
    subloading_evolution_rate: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        critical_state_slope: ArrayLike,
        compression_ratio: ArrayLike,
        structure_degradation_rate: ArrayLike = 10.0,
        subloading_evolution_rate: ArrayLike = 30.0,
        /,
    ) -> None:
        g = _scalar_real(shear_modulus, "shear_modulus")
        k = _scalar_real(bulk_modulus, "bulk_modulus")
        m = _scalar_real(critical_state_slope, "critical_state_slope")
        d = _scalar_real(compression_ratio, "compression_ratio")
        u_star = _scalar_real(structure_degradation_rate, "structure_degradation_rate")
        u_sub = _scalar_real(subloading_evolution_rate, "subloading_evolution_rate")
        g, k, m, d, u_star, u_sub = _validate_admissible(
            (g, k, m, d, u_star, u_sub),
            (g <= 0.0)
            | (k <= 0.0)
            | (m <= 0.0)
            | (d <= 0.0)
            | (u_star < 0.0)
            | (u_sub <= 0.0),
            "Structured/Subloading MCC parameters are inadmissible.",
        )
        self.shear_modulus = g
        self.bulk_modulus = k
        self.critical_state_slope = m
        self.compression_ratio = d
        self.structure_degradation_rate = u_star
        self.subloading_evolution_rate = u_sub


def _subloading_mcc_principal(
    eigenvalues: Array,
    data: tuple[StructuredSubloadingMCCParameters, Array],
) -> tuple[Array, dict[str, Array]]:
    par, scalars = data
    dtype = eigenvalues.dtype
    g = par.shear_modulus.astype(dtype)
    k = par.bulk_modulus.astype(dtype)
    m = par.critical_state_slope.astype(dtype)
    comp = par.compression_ratio.astype(dtype)
    u_star = par.structure_degradation_rate.astype(dtype)
    u_sub = par.subloading_evolution_rate.astype(dtype)
    pc_old, r_star_old, r_old, e0 = scalars[0], scalars[1], scalars[2], scalars[3]

    admitted = (
        (pc_old > 0.0)
        & (r_star_old > 0.0)
        & (r_star_old <= 1.0)
        & (r_old > 0.0)
        & (r_old <= 1.0)
        & (e0 >= 0.0)
    )
    safe_pc = jnp.where(admitted, pc_old, 1.0)
    safe_rs = jnp.where(admitted, r_star_old, 1.0)
    safe_r = jnp.where(admitted, r_old, 1.0)

    _, _, p_tr, q_tr, s_tr = principal_trial(eigenvalues, g, k)
    p_sub_old = (safe_r / safe_rs) * safe_pc
    f_tr = (q_tr / m) ** 2 + p_tr * (p_tr - p_sub_old)
    scale = jnp.maximum(p_sub_old, jnp.maximum(jnp.abs(p_tr), q_tr))
    tol = jnp.maximum(1.0e-10, 64.0 * jnp.finfo(dtype).eps)
    active = admitted & (f_tr > tol * scale * scale)
    zero = jnp.zeros_like(p_tr)

    def evolve_internal(
        p_val: Array, q_val: Array, dlam: Array
    ) -> tuple[Array, Array, Array]:
        del dlam
        # Exact volumetric and deviatoric elastic-plastic increments matching r_p = r_q = 0.
        d_eps_v_p = (p_val - p_tr) / k
        d_eps_q_p = jnp.maximum(q_tr - q_val, zero) / (3.0 * g)
        norm_p = _safe_sqrt(d_eps_v_p * d_eps_v_p + d_eps_q_p * d_eps_q_p)
        pc_cur = safe_pc * jnp.exp(jnp.clip(-d_eps_v_p / comp, -20.0, 20.0))
        # Exact logistic ODE solution for structure degradation R* -> 1 in (0, 1].
        ratio_rs = (1.0 - safe_rs) / safe_rs
        r_star_cur = 1.0 / (1.0 + ratio_rs * jnp.exp(-u_star * norm_p))
        # Exact ODE solution for subloading ratio R -> 1 in (0, 1].
        r_cur = jnp.exp(jnp.log(safe_r) * jnp.exp(-u_sub * norm_p))
        return pc_cur, r_star_cur, r_cur

    def solve_plastic(_: None) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        p_ref = jnp.maximum(p_sub_old, 1.0)
        root_plan = VectorLocalRootPlan(
            3,
            maximum_steps=_SUBLOADING_ROOT.maximum_steps,
            tolerance=max(_SUBLOADING_ROOT.tolerance, 64.0 * float(jnp.finfo(dtype).eps)),
            plan_id="structured-subloading-mcc-return",
        )

        def residual(x: Array) -> Array:
            p_val = x[0] * p_ref
            q_val = x[1] * p_ref
            dlam = x[2] / p_ref
            pc_c, rs_c, r_c = evolve_internal(p_val, q_val, dlam)
            p_sub = (r_c / rs_c) * pc_c
            r_p = (p_val - p_tr + k * dlam * (2.0 * p_val - p_sub)) / p_ref
            r_q = (q_val - q_tr + 6.0 * g * dlam * q_val / (m * m)) / p_ref
            r_f = (q_val / m) ** 2 / (p_ref * p_ref) + (p_val / p_ref) * (
                (p_val - p_sub) / p_ref
            )
            return jnp.stack((r_p, r_q, r_f))

        guess = jax.lax.stop_gradient(
            jnp.stack(
                (
                    jnp.maximum(p_tr, 0.1 * p_sub_old) / p_ref,
                    0.9 * jnp.maximum(q_tr, zero) / p_ref,
                    jnp.asarray(1.0e-4, dtype=dtype),
                )
            )
        )
        sol, ev = root_plan.solve_with_diagnostics(residual, guess)
        p_val = sol[0] * p_ref
        q_val = jnp.maximum(sol[1] * p_ref, zero)
        dlam = jnp.maximum(sol[2] / p_ref, zero)
        pc_c, rs_c, r_c = evolve_internal(p_val, q_val, dlam)
        kkt_ok = (sol[2] >= -tol) & (sol[1] >= -tol)
        return p_val, q_val, dlam, pc_c, rs_c, r_c, ev.converged & ev.finite & kkt_ok

    p_new, q_new, dlam, pc_new, rs_new, r_new, root_ok = domain_cond(
        active,
        solve_plastic,
        lambda _: (p_tr, q_tr, zero, safe_pc, safe_rs, safe_r, jnp.asarray(True)),
        None,
    )
    p_sub_new = (r_new / rs_new) * pc_new
    pos_q = q_tr > 0.0
    ratio = jnp.where(pos_q, q_new / jnp.where(pos_q, q_tr, 1.0), 1.0)
    tau = ratio * s_tr - p_new
    corrected = elastic_principal_metric(tau, g, k)
    energy = (q_new * q_new) / (6.0 * g) + (p_new * p_new) / (2.0 * k)
    dissipation = jnp.maximum(
        q_new * jnp.maximum(q_tr - q_new, zero) / (3.0 * g) + p_new * (p_tr - p_new) / k,
        zero,
    )
    y_res = (q_new / m) ** 2 + p_new * (p_new - p_sub_new)
    successful = (
        admitted
        & root_ok
        & (pc_new > 0.0)
        & (rs_new > 0.0)
        & (rs_new <= 1.0 + 1.0e-12)
        & (r_new > 0.0)
        & (r_new <= 1.0 + 1.0e-12)
        & jnp.isfinite(y_res)
        & (y_res <= tol * (scale * scale + 1.0))
    )
    return jnp.stack((tau, corrected)), {
        "scalars": jnp.stack((pc_new, rs_new, r_new, e0)),
        "successful": successful,
        "branch_code": jnp.where(active, 1, 0).astype(jnp.int32),
        "strict_branch": jnp.abs(f_tr) > tol * scale * scale,
        "energy": energy,
        "dissipation": dissipation,
        "yield_residual": y_res,
        "plastic_multiplier": dlam,
        "preconsolidation_pressure": pc_new,
        "structure_ratio": rs_new,
        "subloading_ratio": r_new,
        "subloading_pressure": p_sub_new,
        "mean_pressure": p_new,
        "equivalent_stress": q_new,
    }


@final
class StructuredSubloadingMCCMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Structured/subloading Modified Cam-Clay with smooth sub-yield plasticity."""

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (10,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {"kind": "structured-subloading-mcc-mpm", "return": "vector-local-root-3"}
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return initialize_metric_state(batch_shape, dtype, scalars=(1.0e5, 1.0, 1.0, 0.8))

    @checked
    def initialize_state_from_stress(
        self,
        kirchhoff_stress: ArrayLike,
        parameters: StructuredSubloadingMCCParameters,
        /,
        *,
        preconsolidation_pressure: ArrayLike,
        structure_ratio: ArrayLike = 0.5,
        subloading_ratio: ArrayLike | None = None,
        initial_void_ratio: ArrayLike = 0.8,
    ) -> PrestressedMaterialState:
        stress = jnp.asarray(kirchhoff_stress)
        dtype = stress.dtype
        shape = stress.shape[:-2]
        pc = jnp.broadcast_to(jnp.asarray(preconsolidation_pressure, dtype=dtype), shape)
        r_star = jnp.broadcast_to(jnp.asarray(structure_ratio, dtype=dtype), shape)
        e0 = jnp.broadcast_to(jnp.asarray(initial_void_ratio, dtype=dtype), shape)
        if subloading_ratio is None:
            p = -jnp.trace(stress, axis1=-2, axis2=-1) / 3.0
            identity = jnp.broadcast_to(jnp.eye(3, dtype=dtype), stress.shape)
            s = stress + p[..., None, None] * identity
            q_sq = 1.5 * jnp.sum(s * s, axis=(-2, -1))
            m = parameters.critical_state_slope.astype(dtype)
            p_eq = p + q_sq / (m * m * jnp.maximum(p, 1.0e-12))
            r_val = jnp.clip(p_eq * r_star / jnp.maximum(pc, 1.0e-12), 1.0e-4, 1.0)
        else:
            r_val = jnp.broadcast_to(jnp.asarray(subloading_ratio, dtype=dtype), shape)
        scalars = jnp.stack((pc, r_star, r_val, e0), axis=-1)

        def yield_fn(
            tau: Array, par: StructuredSubloadingMCCParameters, sc: Array
        ) -> Array:
            p = -jnp.trace(tau) / 3.0
            s = tau + p * jnp.eye(3, dtype=tau.dtype)
            q_sq = 1.5 * jnp.sum(s * s)
            m = par.critical_state_slope.astype(tau.dtype)
            p_sub = (sc[2] / sc[1]) * sc[0]
            return q_sq / (m * m) + p * (p - p_sub)

        res = initialize_state_from_stress(stress, parameters, scalars, yield_fn)
        valid_meta = (
            (pc > 0.0)
            & (r_star > 0.0)
            & (r_star <= 1.0)
            & (r_val > 0.0)
            & (r_val <= 1.0)
            & (e0 >= 0.0)
        )
        return PrestressedMaterialState(
            res.state, res.admissible & valid_meta, res.yield_value
        )

    def _point(
        self,
        f: Array,
        history: Array,
        rho: Array,
        parameters: StructuredSubloadingMCCParameters,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        return evaluate_principal_point(
            f,
            history,
            rho,
            parameters,
            _subloading_mcc_principal,
            function_id="structured-subloading-mcc",
            step_size=dt,
            wave_modulus=parameters.bulk_modulus + 4.0 * parameters.shear_modulus / 3.0,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StructuredSubloadingMCCParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("Structured/Subloading MCC deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (10,):
            raise ValueError("Structured/Subloading MCC history must have width 10.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        outputs = jax.vmap(lambda f, h, r: self._point(f, h, r, parameters, dt))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 10)),
            density.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (10,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StructuredSubloadingMCCParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, r: Array) -> Array:
            return self._point(f, h, r, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 10)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.diagnostics["tangent_successful"] & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 6. StrainSofteningMohrCoulombMPMPlan
# ---------------------------------------------------------------------------


@final
class StrainSofteningMohrCoulombParameters(StrictModule, NonTrainableState):
    """Piecewise-linear ``(cohesion, friction_angle, dilation_angle)`` vs ``eps_p``."""

    shear_modulus: Array
    bulk_modulus: Array
    plastic_strain_knots: Array
    cohesion_values: Array
    friction_angle_values: Array
    dilation_angle_values: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        plastic_strain_knots: ArrayLike,
        cohesion_values: ArrayLike,
        friction_angle_values: ArrayLike,
        dilation_angle_values: ArrayLike,
        /,
    ) -> None:
        g = _scalar_real(shear_modulus, "shear_modulus")
        k = _scalar_real(bulk_modulus, "bulk_modulus")
        g, k = _validate_admissible(
            (g, k),
            (g <= 0.0) | (k <= 0.0),
            "Strain-softening Mohr-Coulomb elastic moduli must be positive.",
        )
        knots = np.asarray(plastic_strain_knots, dtype=np.float64)
        coh = np.asarray(cohesion_values, dtype=np.float64)
        phi = np.asarray(friction_angle_values, dtype=np.float64)
        psi = np.asarray(dilation_angle_values, dtype=np.float64)
        if (
            knots.ndim != 1
            or knots.size == 0
            or coh.shape != knots.shape
            or phi.shape != knots.shape
            or psi.shape != knots.shape
            or np.any(~np.isfinite(knots))
            or np.any(~np.isfinite(coh))
            or np.any(~np.isfinite(phi))
            or np.any(~np.isfinite(psi))
            or np.any(knots < 0.0)
            or (knots.size > 1 and np.any(np.diff(knots) <= 0.0))
            or np.any(coh < 0.0)
            or np.any((phi < 0.0) | (phi >= pi / 2.0))
            or np.any((psi <= -pi / 2.0) | (psi >= pi / 2.0))
        ):
            raise ValueError("Strain-softening Mohr-Coulomb tables are inadmissible.")
        self.shear_modulus = g
        self.bulk_modulus = k
        self.plastic_strain_knots = jnp.asarray(knots)
        self.cohesion_values = jnp.asarray(coh)
        self.friction_angle_values = jnp.asarray(phi)
        self.dilation_angle_values = jnp.asarray(psi)

    def strength_at(self, plastic_strain: Array, /) -> tuple[Array, Array, Array]:
        dtype = plastic_strain.dtype
        knots = self.plastic_strain_knots.astype(dtype)
        c = _piecewise_linear(plastic_strain, knots, self.cohesion_values.astype(dtype))
        phi = _piecewise_linear(
            plastic_strain, knots, self.friction_angle_values.astype(dtype)
        )
        psi = _piecewise_linear(
            plastic_strain, knots, self.dilation_angle_values.astype(dtype)
        )
        return c, phi, psi


def _mc_return_instantaneous(
    ordered_trial: Array,
    g: Array,
    bulk: Array,
    cohesion: Array,
    phi: Array,
    psi: Array,
    tolerance: Array,
) -> tuple[Array, Array, Array]:
    """Closed-form ordered Mohr-Coulomb return with instantaneous ``(c, phi, psi)``."""
    dtype = ordered_trial.dtype
    n = _plane_normals(phi)
    b = _plane_normals(psi)
    elasticity = 2.0 * g * jnp.eye(3, dtype=dtype) + (bulk - 2.0 * g / 3.0) * jnp.ones(
        (3, 3), dtype=dtype
    )
    strength = 2.0 * cohesion * jnp.cos(phi)
    f = n @ ordered_trial - strength
    d = n[0] @ elasticity @ b[0]
    zero = jnp.zeros((), dtype=dtype)

    def plastic(_: None) -> tuple[Array, Array, Array]:
        gamma = f[0] / jnp.where(d != 0.0, d, 1.0)
        face = ordered_trial - elasticity @ (gamma * b[0])
        face_ok = (d > 0.0) & (gamma >= 0.0) & jnp.all(face[:-1] - face[1:] >= 0.0)

        def edge(idx: int) -> tuple[Array, Array, Array]:
            o = n[0] @ elasticity @ b[idx]
            summed = (f[0] + f[idx]) / jnp.where(d + o != 0.0, d + o, 1.0)
            diff = (f[0] - f[idx]) / jnp.where(d - o != 0.0, d - o, 1.0)
            m = jnp.stack((0.5 * (summed + diff), 0.5 * (summed - diff)))
            ret = ordered_trial - elasticity @ (m[0] * b[0] + m[1] * b[idx])
            res = n @ ret - strength
            ok = (
                (d + o > 0.0)
                & (d - o > 0.0)
                & jnp.all(m >= 0.0)
                & jnp.all(ret[:-1] - ret[1:] >= -tolerance)
                & jnp.all(res <= tolerance)
            )
            return ret, summed, ok

        left, left_g, left_ok = edge(1)
        right, right_g, right_ok = edge(2)

        def apex(_: None) -> tuple[Array, Array, Array]:
            mean = jnp.mean(ordered_trial)
            num = jnp.sin(phi) * mean - cohesion * jnp.cos(phi)
            den = 2.0 * bulk * jnp.sin(phi) * jnp.sin(psi)
            inc = (ordered_trial - mean) / (2.0 * g)
            min_g = jnp.maximum(
                inc[0] / (1.0 + jnp.sin(psi)), -inc[2] / (1.0 - jnp.sin(psi))
            )
            total = jnp.where(den != 0.0, num / jnp.where(den != 0.0, den, 1.0), min_g)
            hydro = mean - 2.0 * bulk * jnp.sin(psi) * total
            ok = (total >= 0.0) & (
                (den > 0.0) | ((den == 0.0) & (jnp.abs(num) <= tolerance))
            )
            return (
                jnp.full_like(ordered_trial, hydro),
                total,
                jnp.where(ok, 3, -1).astype(jnp.int32),
            )

        return jax.lax.cond(
            face_ok,
            lambda _: (face, gamma, jnp.asarray(1, dtype=jnp.int32)),
            lambda _: jax.lax.cond(
                left_ok,
                lambda _: (left, left_g, jnp.asarray(2, dtype=jnp.int32)),
                lambda _: jax.lax.cond(
                    right_ok,
                    lambda _: (right, right_g, jnp.asarray(2, dtype=jnp.int32)),
                    apex,
                    None,
                ),
                None,
            ),
            None,
        )

    return jax.lax.cond(
        f[0] <= 0.0,
        lambda _: (ordered_trial, zero, jnp.asarray(0, dtype=jnp.int32)),
        plastic,
        None,
    )


def _ssmc_principal(
    eigenvalues: Array,
    data: tuple[tuple[StrainSofteningMohrCoulombParameters, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    (par, driving_base), scalars = data
    dtype = eigenvalues.dtype
    zero = jnp.zeros((), dtype=dtype)
    g = par.shear_modulus.astype(dtype)
    bulk = par.bulk_modulus.astype(dtype)
    eps_p_old = scalars[0]
    drive_ok = jnp.isfinite(driving_base) & (driving_base >= 0.0)
    base_drive = jnp.where(drive_ok, driving_base, zero)
    c0, phi0, psi0 = par.strength_at(base_drive)
    _, trial, _, _, _ = principal_trial(eigenvalues, g, bulk)
    order = jnp.argsort(trial)[::-1]
    ordered = trial[order]
    scale = jnp.maximum(jnp.maximum(g, bulk), jnp.maximum(jnp.max(jnp.abs(trial)), c0))
    tol = jnp.maximum(1.0e-10, 64.0 * jnp.finfo(dtype).eps) * scale
    f0 = _plane_normals(phi0)[0] @ ordered - 2.0 * c0 * jnp.cos(phi0)
    yielding = f0 > 0.0

    def solve_implicit(operand: None) -> tuple[Array, Array]:
        del operand
        root_plan = _SSMC_ROOT_F32 if dtype == jnp.dtype(jnp.float32) else _SSMC_ROOT_F64
        _, gamma0, _ = _mc_return_instantaneous(ordered, g, bulk, c0, phi0, psi0, tol)
        gamma_scale = jnp.maximum(gamma0, jnp.asarray(1.0e-8, dtype=dtype))

        def residual(gam: Array) -> Array:
            gam_pos = jnp.maximum(gam, zero)
            c_g, phi_g, psi_g = par.strength_at(base_drive + gam_pos)
            _, gam_mc, _ = _mc_return_instantaneous(
                ordered, g, bulk, c_g, phi_g, psi_g, tol
            )
            return (gam - gam_mc) / gamma_scale

        gam_root, ev = root_plan.solve_with_diagnostics(
            residual, jax.lax.stop_gradient(gamma0)
        )
        gam_ok = ev.converged & ev.finite & (gam_root >= -1.0e-10 * gamma_scale)
        return jnp.maximum(gam_root, zero), gam_ok

    gamma_impl, root_ok = domain_cond(
        yielding,
        solve_implicit,
        lambda _: (zero, jnp.asarray(True)),
        None,
    )
    driving_new = base_drive + gamma_impl
    cohesion, phi, psi = par.strength_at(driving_new)
    returned, gamma_ret, branch = _mc_return_instantaneous(
        ordered, g, bulk, cohesion, phi, psi, tol
    )
    gamma = jnp.where(yielding, gamma_impl, zero)
    eps_p_new = eps_p_old + gamma
    tau = returned[jnp.argsort(order)]
    metric = elastic_principal_metric(tau, g, bulk)
    mean = jnp.mean(returned)
    inc = (ordered - returned - jnp.mean(ordered - returned)) / (2.0 * g) + jnp.mean(
        ordered - returned
    ) / (3.0 * bulk)
    residuals = _plane_normals(phi) @ returned - 2.0 * cohesion * jnp.cos(phi)
    consistency_ok = jnp.abs(gamma - gamma_ret) <= jnp.maximum(
        1.0e-8, 64.0 * jnp.finfo(dtype).eps
    ) * jnp.maximum(gamma, 1.0)
    return jnp.stack((tau, metric)), {
        "scalars": eps_p_new[None],
        "successful": (
            (branch >= 0)
            & root_ok
            & consistency_ok
            & drive_ok
            & (eps_p_old >= 0.0)
            & jnp.all(residuals <= tol)
        ),
        "branch_code": branch,
        "strict_branch": jnp.abs(f0) > tol,
        "energy": jnp.sum((returned - mean) ** 2) / (4.0 * g) + mean**2 / (2.0 * bulk),
        "dissipation": jnp.maximum(returned @ inc, 0.0),
        "yield_residual": jnp.max(residuals),
        "plastic_multiplier": gamma,
        "cohesion": cohesion,
        "friction_angle": phi,
        "dilation_angle": psi,
        "equivalent_plastic_strain": eps_p_new,
        "driving_plastic_strain": driving_new,
    }


@final
class StrainSofteningMohrCoulombMPMPlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Piecewise-linear strain-softening Mohr-Coulomb composable with nonlocal/VP plans."""

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (7,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "strain-softening-mohr-coulomb-mpm",
                "softening": "implicit-piecewise-linear-cohesion-friction-dilation",
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return initialize_metric_state(batch_shape, dtype)

    def _point(
        self,
        f: Array,
        history: Array,
        rho: Array,
        parameters: StrainSofteningMohrCoulombParameters,
        dt: Array,
        driving_strain: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        return evaluate_principal_point(
            f,
            history,
            rho,
            (parameters, driving_strain),
            _ssmc_principal,
            function_id="strain-softening-mc",
            step_size=dt,
            wave_modulus=parameters.bulk_modulus + 4.0 * parameters.shear_modulus / 3.0,
        )

    def _evaluate_with_driving(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StrainSofteningMohrCoulombParameters,
        step_size: ArrayLike,
        driving_strain: Array | None,
    ) -> MPMConstitutiveResponse:
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("Strain-softening MC deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (7,):
            raise ValueError("Strain-softening MC history must have width 7.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        drive = (
            history[..., 6]
            if driving_strain is None
            else jnp.broadcast_to(
                jnp.asarray(driving_strain, dtype=deformation.dtype), shape
            )
        )
        outputs = jax.vmap(lambda f, h, r, d: self._point(f, h, r, parameters, dt, d))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 7)),
            density.reshape((-1,)),
            drive.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (7,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StrainSofteningMohrCoulombParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        return self._evaluate_with_driving(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            step_size,
            None,
        )

    @checked
    def evaluate_with_nonlocal(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StrainSofteningMohrCoulombParameters,
        nonlocal_plan: NonlocalSofteningPlan,
        nonlocal_plastic_strain: ArrayLike,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        """Compose piecewise-linear softening with Phydrax's ``NonlocalSofteningPlan``.

        Passes the regularized nonlocal strain separately as the softening
        driver without overwriting or diffusing local ``history[..., 6]`` on
        elastic steps.
        """
        del time
        deformation = jnp.asarray(deformation_gradient)
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        regularized = nonlocal_plan.regularize(
            history[..., 6], nonlocal_plastic_strain, step_size
        )
        return self._evaluate_with_driving(
            deformation,
            history,
            reference_density,
            parameters,
            step_size,
            regularized,
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: StrainSofteningMohrCoulombParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, r: Array) -> Array:
            return self._point(f, h, r, parameters, dt, h[6])[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 7)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = (
            response.successful
            & response.diagnostics["tangent_successful"]
            & jnp.all(jnp.isfinite(tangent), axis=(-4, -3, -2, -1))
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


# ---------------------------------------------------------------------------
# 7. TensileVolumeMemoryMPMWrapper (Pradhana et al. v_gain)
# ---------------------------------------------------------------------------


@final
class TensileVolumeMemoryMPMWrapper(AbstractImplicitMPMConstitutivePlan):
    """Pradhana et al. tensile volume-gain memory (``v_gain``) wrapper.

    Tracks accumulated plastic volumetric expansion under tension/dilation in
    ``v_gain >= 0`` (final scalar entry of material state). During subsequent
    re-compaction, volumetric compression first consumes ``v_gain`` with zero
    spurious compressive stress buildup before re-engaging bulk stiffness once
    ``v_gain`` reaches zero.
    """

    base_plan: AbstractMPMConstitutivePlan
    base_state_width: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(self, base_plan: AbstractMPMConstitutivePlan, /) -> None:
        _require_hencky_metric_base_plan(
            base_plan,
            "TensileVolumeMemoryMPMWrapper",
            allow_nonlinear_mcc=True,
            allow_viscoplastic=True,
        )
        width = int(prod(base_plan.state_shape))
        self.base_plan = base_plan
        self.base_state_width = width
        self.dimension = 3
        self.kinematics = base_plan.kinematics
        self.state_shape = (width + 1,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=base_plan.capabilities.has_free_energy,
            has_algorithmic_tangent=True,
            has_dissipation=base_plan.capabilities.has_dissipation,
            has_tension_compression_split=base_plan.capabilities.has_tension_compression_split,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {"kind": "tensile-volume-memory-mpm-wrapper", "base_plan": base_plan.plan_id}
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        base = self.base_plan.initialize_state(tuple(batch_shape), dtype).reshape(
            tuple(batch_shape) + (self.base_state_width,)
        )
        v_gain = jnp.zeros(tuple(batch_shape) + (1,), dtype=dtype)
        return jnp.concatenate((base, v_gain), axis=-1)

    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("TensileVolumeMemory deformation must end in 3x3.")
        dtype = deformation.dtype
        shape = deformation.shape[:-2]
        state = jnp.asarray(committed_state, dtype=dtype)
        if state.shape != shape + self.state_shape:
            raise ValueError("TensileVolumeMemory state shape mismatch.")
        flat_f = deformation.reshape((-1, 3, 3))
        flat_state = state.reshape((-1, self.state_shape[0]))
        base_old = flat_state[:, : self.base_state_width]
        v_gain_old = flat_state[:, -1]

        def pre_adjust(
            f: Array, base_h: Array, v_gain: Array
        ) -> tuple[Array, Array, Array, Array]:
            jac = determinant_small_linear(_SOLVE3, f)
            det_c = determinant_small_linear(_SOLVE3, unpack_metric(base_h[:6]))
            ok = (jac > 0.0) & (det_c > 0.0) & (v_gain >= 0.0) & jnp.isfinite(v_gain)
            log_je_tr = jnp.where(
                ok,
                jnp.log(jnp.where(ok, jac, 1.0))
                + 0.5 * jnp.log(jnp.where(ok, det_c, 1.0)),
                0.0,
            )
            v_consume = jnp.where(
                ok & (log_je_tr < 0.0), jnp.minimum(v_gain, -log_je_tr), 0.0
            )
            scale_s = jnp.exp(v_consume / 3.0)
            return scale_s * f, scale_s, v_consume, log_je_tr + v_consume

        f_eff, scale_s, v_consume, log_je_eff_tr = jax.vmap(pre_adjust)(
            flat_f, base_old, v_gain_old
        )
        base_resp = self.base_plan.evaluate(
            f_eff.reshape(shape + (3, 3)),
            base_old.reshape(shape + self.base_plan.state_shape),
            reference_density,
            parameters,
            time,
            step_size,
        )
        base_new = base_resp.trial_state.reshape((-1, self.base_state_width))
        p_eff = base_resp.first_piola.reshape((-1, 3, 3))

        def post_adjust(
            f_e: Array,
            s_val: Array,
            v_g: Array,
            v_c: Array,
            log_je_tr: Array,
            b_new: Array,
            p_e: Array,
        ) -> tuple[Array, Array, Array]:
            jac_e = determinant_small_linear(_SOLVE3, f_e)
            det_c_new = determinant_small_linear(_SOLVE3, unpack_metric(b_new[:6]))
            ok = (jac_e > 0.0) & (det_c_new > 0.0)
            log_je_after = jnp.where(
                ok,
                jnp.log(jnp.where(ok, jac_e, 1.0))
                + 0.5 * jnp.log(jnp.where(ok, det_c_new, 1.0)),
                0.0,
            )
            d_vol_exp = jnp.maximum(
                jnp.maximum(log_je_tr, 0.0) - jnp.maximum(log_je_after, 0.0),
                0.0,
            )
            v_gain_next = jnp.maximum(v_g - v_c + d_vol_exp, 0.0)
            # Rescale pulled-back C_p^{-1} by s^2 so metric aligns with physical F.
            rescaled_metric = (s_val * s_val) * b_new[:6]
            b_phys = jnp.concatenate((rescaled_metric, b_new[6:]), axis=0)
            # Physical first Piola stress with respect to F = F_eff / s: P = s * P_eff.
            return s_val * p_e, b_phys, v_gain_next

        p_phys, base_phys, v_gain_new = jax.vmap(post_adjust)(
            f_eff, scale_s, v_gain_old, v_consume, log_je_eff_tr, base_new, p_eff
        )
        valid = (
            base_resp.successful.reshape((-1,))
            & (v_gain_old >= 0.0)
            & jnp.isfinite(v_gain_new)
        )
        next_flat = jnp.concatenate((base_phys, v_gain_new[:, None]), axis=-1)
        diagnostics = dict(base_resp.diagnostics)
        diagnostics["volume_gain"] = v_gain_new.reshape(shape)
        diagnostics["volume_gain_consumed"] = v_consume.reshape(shape)
        return MPMConstitutiveResponse(
            jnp.where(valid[:, None, None], p_phys, 0.0).reshape(shape + (3, 3)),
            jnp.where(valid[:, None], next_flat, flat_state).reshape(
                shape + self.state_shape
            ),
            base_resp.reference_energy_density,
            base_resp.maximum_wave_speed,
            dissipation_increment=base_resp.dissipation_increment,
            branch_code=base_resp.branch_code,
            suggested_step=base_resp.suggested_step,
            successful=valid.reshape(shape),
            admissible=(base_resp.admissible.reshape((-1,)) & valid).reshape(shape),
            diagnostics=diagnostics,
        )

    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )

        def point_stress(f: Array, h: Array, rho: Array) -> Array:
            return self.evaluate(
                f[None, ...], h[None, ...], rho[None], parameters, time, step_size
            ).first_piola[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1,) + self.state_shape),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


__all__ = [
    "LodeAngleFormulation",
    "MuIModifiedCamClayMPMConstitutivePlan",
    "MuIModifiedCamClayParameters",
    "SANISANDMSMPMConstitutivePlan",
    "SANISANDMSParameters",
    "StateDependentGeotechMPMConstitutivePlan",
    "StateDependentGeotechParameters",
    "StrainSofteningMohrCoulombMPMPlan",
    "StrainSofteningMohrCoulombParameters",
    "StructuredSubloadingMCCMPMConstitutivePlan",
    "StructuredSubloadingMCCParameters",
    "TensileVolumeMemoryMPMWrapper",
    "ViscoplasticFormulation",
    "ViscoplasticMPMWrapperPlan",
]
