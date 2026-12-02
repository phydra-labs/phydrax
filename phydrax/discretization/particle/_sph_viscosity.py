#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Physical, generalized-Newtonian, stress-divergence, implicit, and micropolar SPH viscosity."""

from __future__ import annotations

import functools
from math import isfinite
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    ArraySpace,
    ConjugateGradient,
    DifferentiationPolicy,
    FailurePolicy,
    GMRES,
    LinearSolvePolicy,
    LinearSystem,
    MaterializationPolicy,
    OperatorCapabilities,
    OperatorProperties,
    PCG,
    PreconditionerCostEstimate,
    PreconditionerProperties,
    PreconditioningPolicy,
    SmallLinearSolvePlan,
    solve,
    solve_small_linear,
    TolerancePolicy,
)
from ...rheology import GeneralizedNewtonianLaw, MuILaw, MuIParameters, ViscoelasticLaw
from ...sparse import EdgeRelation, RelationExecutionPlan, RelationExecutionState
from ...typing import parse
from ._core import ParticleDiscretization
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
)
from ._precision import (
    ParticleAccumulation,
    ParticleExecutionPolicy,
    ParticlePrecisionPolicy,
)
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_operators import (
    _resolve_kernel_gradient_and_mask,
    _sph_deviatoric_stress_pair_exchange,
    _validated_active_density,
    NonNewtonianWallShearState,
    sph_velocity_gradient,
    SPHVelocityGradientState,
    SPHViscousForceResult,
)
from ._stabilization import SPHFirstOrderCorrectionState


ImplicitViscositySolverKind: TypeAlias = Literal["cg", "gmres"]


class AbstractSPHViscosityPlan(StrictModule, NonTrainableState):
    """Base contract for physical SPH viscosity formulations."""

    plan_id: eqx.AbstractVar[str]


@final
class MorrisViscosityPlan(AbstractSPHViscosityPlan):
    """Symmetric Morris physical viscosity with constant kinematic viscosity."""

    kinematic_viscosity: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kinematic_viscosity: float,
        /,
        *,
        regularization: float = 0.01,
        plan_id: str | None = None,
    ) -> None:
        viscosity = float(kinematic_viscosity)
        epsilon = float(regularization)
        if not np.isfinite(viscosity) or viscosity < 0.0:
            raise ValueError("kinematic_viscosity must be finite and non-negative.")
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "morris-viscosity-plan",
                "kinematic_viscosity": viscosity,
                "regularization": epsilon,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.kinematic_viscosity = viscosity
        self.regularization = epsilon
        self.plan_id = identifier

    def explicit_viscous_step_limit(
        self,
        smoothing_length: ArrayLike,
        /,
        *,
        viscous_cfl: float = 0.125,
    ) -> Array:
        """Return explicit viscous stability timestep C_visc * h^2 / nu."""
        cfl = float(viscous_cfl)
        if not isfinite(cfl) or cfl <= 0.0:
            raise ValueError("viscous_cfl must be finite and positive.")
        h = jnp.asarray(smoothing_length)
        if not jnp.issubdtype(h.dtype, jnp.inexact):
            h = h.astype(jnp.float64)
        dtype = h.dtype
        if self.kinematic_viscosity == 0.0:
            return jnp.full_like(h, jnp.inf)
        return (
            jnp.asarray(cfl, dtype=dtype)
            * (h * h)
            / jnp.asarray(self.kinematic_viscosity, dtype=dtype)
        )


def _evaluate_rheology_viscosity(
    law: GeneralizedNewtonianLaw | MuILaw,
    shear_rate: Array,
    *,
    pressure: ArrayLike | None,
    mu_i_parameters: MuIParameters | None,
    maximum_viscosity_pa_s: float | None,
) -> Array:
    dtype = shear_rate.dtype
    if isinstance(law, GeneralizedNewtonianLaw):
        mu = law.viscosity(shear_rate).viscosity_pa_s.astype(dtype)
    elif isinstance(law, MuILaw):
        if pressure is None or mu_i_parameters is None:
            raise ValueError("MuILaw evaluation requires pressure and mu_i_parameters.")
        if not isinstance(mu_i_parameters, MuIParameters):
            raise TypeError("mu_i_parameters must be a MuIParameters instance.")
        mu = law.evaluate(
            shear_rate,
            jnp.asarray(pressure, dtype=dtype),
            mu_i_parameters,
        ).apparent_viscosity_pa_s.astype(dtype)
    else:
        raise TypeError("law must be a GeneralizedNewtonianLaw or MuILaw.")
    if maximum_viscosity_pa_s is not None:
        cap = jnp.asarray(maximum_viscosity_pa_s, dtype=dtype)
        finite = jnp.isfinite(mu)
        safe_mu = jnp.where(finite, mu, cap)
        mu = jnp.where(finite, jnp.minimum(safe_mu, cap), cap)
    return mu


def _harmonic_pair_viscosity(
    mu_left: Array,
    mu_right: Array,
    viscosity_floor: float,
    /,
) -> Array:
    dtype = mu_left.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    floor = jnp.asarray(viscosity_floor, dtype=dtype)
    mu_sum = mu_left + mu_right
    positive = (mu_left > zero) & (mu_right > zero) & (mu_sum > zero)
    safe_sum = jnp.where(positive, jnp.maximum(mu_sum, floor), jnp.asarray(1.0, dtype))
    return jnp.where(positive, two * mu_left * mu_right / safe_sum, zero)


def _validate_positive_finite(value: float, name: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _validate_nonnegative_finite(value: float, name: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return resolved


@final
class HarmonicApparentViscosityPlan(AbstractSPHViscosityPlan):
    """Cleary-Monaghan harmonic apparent viscosity coupled to native rheology."""

    law: GeneralizedNewtonianLaw | MuILaw
    regularization: float = eqx.field(static=True)
    viscosity_floor: float = eqx.field(static=True)
    maximum_viscosity_pa_s: float | None = eqx.field(static=True)
    viscous_cfl: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        law: GeneralizedNewtonianLaw | MuILaw,
        /,
        *,
        regularization: float = 0.01,
        viscosity_floor: float = 1e-30,
        maximum_viscosity_pa_s: float | None = None,
        viscous_cfl: float = 0.125,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(law, (GeneralizedNewtonianLaw, MuILaw)):
            raise TypeError("law must be a GeneralizedNewtonianLaw or MuILaw.")
        reg = _validate_positive_finite(regularization, "regularization")
        floor = _validate_positive_finite(viscosity_floor, "viscosity_floor")
        cfl = _validate_positive_finite(viscous_cfl, "viscous_cfl")
        cap = (
            None
            if maximum_viscosity_pa_s is None
            else _validate_positive_finite(
                maximum_viscosity_pa_s, "maximum_viscosity_pa_s"
            )
        )
        generated = canonical_fingerprint(
            {
                "kind": "harmonic-apparent-viscosity-plan",
                "law": law.law_id,
                "regularization": reg,
                "viscosity_floor": floor,
                "maximum_viscosity_pa_s": cap,
                "viscous_cfl": cfl,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.law = law
        self.regularization = reg
        self.viscosity_floor = floor
        self.maximum_viscosity_pa_s = cap
        self.viscous_cfl = cfl
        self.plan_id = identifier

    def apparent_viscosity(
        self,
        shear_rate: ArrayLike,
        /,
        *,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
    ) -> Array:
        """Evaluate per-particle apparent viscosity mu_i from the configured law."""
        rate = jnp.asarray(shear_rate)
        if not jnp.issubdtype(rate.dtype, jnp.inexact):
            rate = rate.astype(jnp.float64)
        return _evaluate_rheology_viscosity(
            self.law,
            rate,
            pressure=pressure,
            mu_i_parameters=mu_i_parameters,
            maximum_viscosity_pa_s=self.maximum_viscosity_pa_s,
        )

    def explicit_viscous_step_limit(
        self,
        smoothing_length: ArrayLike,
        minimum_density: ArrayLike,
        /,
        *,
        max_shear_rate: ArrayLike | None = None,
        maximum_apparent_viscosity: ArrayLike | None = None,
    ) -> Array:
        """Return explicit viscous CFL limit C_visc * rho_min * h^2 / mu_max."""
        h = jnp.asarray(smoothing_length)
        rho = jnp.asarray(minimum_density)
        dtype = jnp.dtype(np.result_type(h.dtype, rho.dtype, np.float32))
        h = h.astype(dtype)
        rho = rho.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        rho = eqx.error_if(
            rho,
            jnp.any(~jnp.isfinite(rho) | (rho <= zero)),
            "minimum_density must be finite and positive.",
        )
        if maximum_apparent_viscosity is not None:
            mu_max = jnp.asarray(maximum_apparent_viscosity, dtype=dtype)
        elif isinstance(self.law, GeneralizedNewtonianLaw):
            mu_max = self.law.maximum_apparent_viscosity(max_shear_rate).astype(dtype)
        elif self.maximum_viscosity_pa_s is not None:
            mu_max = jnp.asarray(self.maximum_viscosity_pa_s, dtype=dtype)
        else:
            mu_max = jnp.asarray(jnp.inf, dtype=dtype)
        if self.maximum_viscosity_pa_s is not None:
            cap = jnp.asarray(self.maximum_viscosity_pa_s, dtype=dtype)
            finite = jnp.isfinite(mu_max)
            safe_mu_max = jnp.where(finite, mu_max, cap)
            mu_max = jnp.where(finite, jnp.minimum(safe_mu_max, cap), cap)
        cfl = jnp.asarray(self.viscous_cfl, dtype=dtype)
        positive = mu_max > zero
        safe_mu = jnp.where(positive, mu_max, one)
        return jnp.where(positive, cfl * rho * (h * h) / safe_mu, jnp.inf)

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        density: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        correction: SPHFirstOrderCorrectionState | None = None,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
        apparent_viscosity: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> SPHViscousForceResult:
        """Evaluate momentum-conserving, SPD-dissipative harmonic viscous forces."""
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        velocity_ = precision_.evaluation(velocity)
        density_ = precision_.evaluation(density)
        masses_ = precision_.evaluation(particles.safe_masses)
        active = particles.active_mask
        safe_density = _validated_active_density(density_, active)
        dtype = velocity_.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, h, physical_pairs, None, precision_
        )
        if apparent_viscosity is None:
            kinematics = sph_velocity_gradient(
                particles,
                pairs,
                geometry,
                velocity_,
                density_,
                kernel_gradient=grad_w,
                physical_pairs=valid,
                correction=correction,
                execution=execution_,
                precision=precision_,
            )
            mu = self.apparent_viscosity(
                kinematics.shear_rate,
                pressure=pressure,
                mu_i_parameters=mu_i_parameters,
            ).astype(dtype)
        else:
            mu = precision_.evaluation(apparent_viscosity)
            if mu.shape == ():
                mu = jnp.full((particles.capacity,), mu, dtype=dtype)
            if mu.shape != (particles.capacity,):
                raise ValueError(
                    "apparent_viscosity must be scalar or shape (particles,)."
                )
        mu = jnp.where(active, mu, zero)
        left = pairs.left_indices
        right = pairs.right_indices
        valid = valid & active[left] & active[right]
        mu_ij = _harmonic_pair_viscosity(mu[left], mu[right], self.viscosity_floor)
        displacement = precision_.evaluation(geometry.displacement)
        distance = precision_.evaluation(geometry.distance)
        radial_contraction = jnp.sum(displacement * grad_w, axis=-1)
        velocity_difference = velocity_[left] - velocity_[right]
        eps = jnp.asarray(self.regularization, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        denominator = (
            safe_density[left] * safe_density[right] * (distance * distance + eps * h * h)
        )
        # 2 * mu_ij = 4 * mu_i * mu_j / (mu_i + mu_j), matching Morris at constant mu.
        scalar = (
            masses_[left]
            * masses_[right]
            * (two * mu_ij)
            * radial_contraction
            / denominator
        )
        pair_force = jnp.where(
            valid[:, None], scalar[:, None] * velocity_difference, zero
        )
        pair_power = jnp.where(
            valid,
            jnp.sum(velocity_difference * pair_force, axis=-1),
            zero,
        )
        force = scatter_pair_exchange(
            pairs,
            precision_.accumulation(pair_force),
            size=particles.capacity,
            accumulation=execution_.accumulation,
            valid=valid,
        )
        pair_power_certified = precision_.certification(pair_power)
        return SPHViscousForceResult(
            force=precision_.output(force),
            pair_force=precision_.output(pair_force),
            pair_power=pair_power_certified,
            dissipation_rate=-compensated_sum(pair_power_certified),
            positive_power_defect=compensated_sum(
                jnp.maximum(
                    pair_power_certified,
                    jnp.asarray(0.0, dtype=pair_power_certified.dtype),
                )
            ),
        )


@final
class DeviatoricStressDivergencePlan(AbstractSPHViscosityPlan):
    """Conservative SPH deviatoric stress divergence for rheology and corrected SPS-LES."""

    law: GeneralizedNewtonianLaw | MuILaw | ViscoelasticLaw | None
    solvent_viscosity_pa_s: float = eqx.field(static=True)
    smagorinsky_constant: float = eqx.field(static=True)
    filter_width: float | None = eqx.field(static=True)
    maximum_viscosity_pa_s: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        law: GeneralizedNewtonianLaw | MuILaw | ViscoelasticLaw | None = None,
        /,
        *,
        solvent_viscosity_pa_s: float = 0.0,
        smagorinsky_constant: float = 0.0,
        filter_width: float | None = None,
        maximum_viscosity_pa_s: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        if law is not None and not isinstance(
            law, (GeneralizedNewtonianLaw, MuILaw, ViscoelasticLaw)
        ):
            raise TypeError(
                "law must be a GeneralizedNewtonianLaw, MuILaw, ViscoelasticLaw, or None."
            )
        solvent = _validate_nonnegative_finite(
            solvent_viscosity_pa_s, "solvent_viscosity_pa_s"
        )
        smag = _validate_nonnegative_finite(smagorinsky_constant, "smagorinsky_constant")
        width = (
            None
            if filter_width is None
            else _validate_positive_finite(filter_width, "filter_width")
        )
        cap = (
            None
            if maximum_viscosity_pa_s is None
            else _validate_positive_finite(
                maximum_viscosity_pa_s, "maximum_viscosity_pa_s"
            )
        )
        if law is None and solvent == 0.0 and smag == 0.0:
            raise ValueError(
                "DeviatoricStressDivergencePlan requires a constitutive law, "
                "positive solvent_viscosity_pa_s, or positive smagorinsky_constant."
            )
        law_payload: object
        if isinstance(law, (GeneralizedNewtonianLaw, MuILaw)):
            law_payload = law.law_id
        elif isinstance(law, ViscoelasticLaw):
            law_payload = {
                "kind": law.kind,
                "polymer_viscosity_pa_s": law.polymer_viscosity_pa_s,
                "relaxation_time_s": law.relaxation_time_s,
                "finite_extensibility": law.finite_extensibility,
                "mobility_factor": law.mobility_factor,
                "ptt_epsilon": law.ptt_epsilon,
            }
        else:
            law_payload = None
        generated = canonical_fingerprint(
            {
                "kind": "deviatoric-stress-divergence-plan",
                "law": law_payload,
                "solvent_viscosity_pa_s": solvent,
                "smagorinsky_constant": smag,
                "filter_width": width,
                "maximum_viscosity_pa_s": cap,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.law = law
        self.solvent_viscosity_pa_s = solvent
        self.smagorinsky_constant = smag
        self.filter_width = width
        self.maximum_viscosity_pa_s = cap
        self.plan_id = identifier

    def _smagorinsky_stress(
        self,
        kinematics: SPHVelocityGradientState,
        density: ArrayLike,
        smoothing_length: ArrayLike | None,
        /,
    ) -> Array:
        dev = kinematics.deviatoric_strain_rate
        dtype = dev.dtype
        if self.filter_width is not None:
            delta = jnp.asarray(self.filter_width, dtype=dtype)
        elif smoothing_length is not None:
            delta = jnp.asarray(smoothing_length, dtype=dtype)
        else:
            raise ValueError(
                "SPS-LES requires filter_width on the plan or smoothing_length at evaluation."
            )
        rho = jnp.asarray(density, dtype=dtype)
        if rho.shape != (dev.shape[0],):
            raise ValueError("density must have shape (particles,).")
        cs = jnp.asarray(self.smagorinsky_constant, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        # Full corrected Smagorinsky eddy stress: tau_sps = 2 * rho * (C_s * Delta)^2 * |S'| * S'.
        nu_t = (cs * delta) ** 2 * kinematics.shear_rate.astype(dtype)
        return two * (rho * nu_t)[:, None, None] * dev

    def stress_tensor(
        self,
        kinematics: SPHVelocityGradientState,
        density: ArrayLike,
        /,
        *,
        smoothing_length: ArrayLike | None = None,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
        conformation: ArrayLike | None = None,
        polymer_stress: ArrayLike | None = None,
    ) -> Array:
        """Assemble full continuum deviatoric stress tensor tau_i."""
        if not isinstance(kinematics, SPHVelocityGradientState):
            raise TypeError("kinematics must be an SPHVelocityGradientState.")
        dev = kinematics.deviatoric_strain_rate
        dtype = dev.dtype
        two = jnp.asarray(2.0, dtype=dtype)
        tau = jnp.zeros_like(dev)
        if self.solvent_viscosity_pa_s > 0.0:
            tau = tau + two * jnp.asarray(self.solvent_viscosity_pa_s, dtype=dtype) * dev
        if isinstance(self.law, (GeneralizedNewtonianLaw, MuILaw)):
            mu = _evaluate_rheology_viscosity(
                self.law,
                kinematics.shear_rate.astype(dtype),
                pressure=pressure,
                mu_i_parameters=mu_i_parameters,
                maximum_viscosity_pa_s=self.maximum_viscosity_pa_s,
            )
            tau = tau + two * mu[:, None, None] * dev
        elif isinstance(self.law, ViscoelasticLaw):
            if (conformation is None) == (polymer_stress is None):
                raise ValueError(
                    "ViscoelasticLaw requires exactly one of conformation or polymer_stress."
                )
            extra = (
                self.law.stress(jnp.asarray(conformation, dtype=dtype))
                if conformation is not None
                else jnp.asarray(polymer_stress, dtype=dtype)
            )
            if extra.shape != dev.shape:
                raise ValueError(
                    "Polymeric stress tensor must match deviatoric strain shape."
                )
            tau = tau + extra
        elif conformation is not None or polymer_stress is not None:
            raise ValueError(
                "conformation and polymer_stress are only valid for ViscoelasticLaw."
            )
        if self.smagorinsky_constant > 0.0:
            tau = tau + self._smagorinsky_stress(kinematics, density, smoothing_length)
        return tau

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        density: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        correction: SPHFirstOrderCorrectionState | None = None,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
        conformation: ArrayLike | None = None,
        polymer_stress: ArrayLike | None = None,
        wall_shear: NonNewtonianWallShearState | None = None,
        wall_shear_force: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> SPHViscousForceResult:
        """Evaluate conservative deviatoric stress divergence and viscous power evidence."""
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        velocity_ = precision_.evaluation(velocity)
        density_ = precision_.evaluation(density)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, smoothing_length, physical_pairs, None, precision_
        )
        # Variational velocity gradient is the exact discrete adjoint of symmetric stress
        # divergence when no gradient correction matrix is applied.
        formulation: Literal["volume", "variational"] = (
            "volume" if correction is not None else "variational"
        )
        kinematics = sph_velocity_gradient(
            particles,
            pairs,
            geometry,
            velocity_,
            density_,
            kernel_gradient=grad_w,
            physical_pairs=valid,
            correction=correction,
            formulation=formulation,
            execution=execution_,
            precision=precision_,
        )
        tau = self.stress_tensor(
            kinematics,
            density_,
            smoothing_length=smoothing_length,
            pressure=pressure,
            mu_i_parameters=mu_i_parameters,
            conformation=conformation,
            polymer_stress=polymer_stress,
        )
        force, pair_force, wall_force, pair_valid = _sph_deviatoric_stress_pair_exchange(
            particles,
            pairs,
            geometry,
            tau,
            density_,
            kernel_gradient=grad_w,
            physical_pairs=valid,
            wall_shear=wall_shear,
            wall_shear_force=wall_shear_force,
            execution=execution_,
            precision=precision_,
        )
        left = pairs.left_indices
        right = pairs.right_indices
        velocity_diff = precision_.evaluation(velocity_[left] - velocity_[right])
        pair_power = jnp.where(
            pair_valid,
            jnp.sum(velocity_diff * precision_.evaluation(pair_force), axis=-1),
            jnp.asarray(0.0, dtype=velocity_diff.dtype),
        )
        pair_power_cert = precision_.certification(pair_power)
        wall_power_cert = precision_.certification(
            jnp.sum(velocity_ * precision_.evaluation(wall_force), axis=-1)
        )
        total_power = compensated_sum(pair_power_cert) + compensated_sum(wall_power_cert)
        zero_cert = jnp.asarray(0.0, dtype=pair_power_cert.dtype)
        return SPHViscousForceResult(
            force=force,
            pair_force=pair_force,
            pair_power=pair_power_cert,
            dissipation_rate=-total_power,
            positive_power_defect=jnp.maximum(total_power, zero_cert),
        )


# ---------------------------------------------------------------------------
# Implicit Weiler et al. (2018) SPD Viscosity Solver
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _circular_segment_area_unit(ratio: Array) -> Array:
    """Unit-circle circular segment area arccos(u) - u*sqrt(1 - u^2) for u >= 0."""
    dtype = ratio.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    clamped = jnp.clip(ratio, zero, one)
    inside = clamped < one
    safe = jnp.where(inside, clamped, zero)
    area = jnp.arccos(safe) - safe * jnp.sqrt(jnp.maximum(one - safe * safe, zero))
    return jnp.where(inside, area, zero)


@_circular_segment_area_unit.defjvp
def _circular_segment_area_unit_jvp(
    primals: tuple[Array],
    tangents: tuple[Array],
) -> tuple[Array, Array]:
    (ratio,) = primals
    (tangent,) = tangents
    dtype = ratio.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    inside = (ratio >= zero) & (ratio < one)
    safe = jnp.where(inside, ratio, zero)
    deriv = jnp.where(
        inside,
        -two * jnp.sqrt(jnp.maximum(one - safe * safe, zero)),
        zero,
    )
    return _circular_segment_area_unit(ratio), deriv * tangent


def _prepare_endpoint_scatter(
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    *,
    size: int,
) -> RelationExecutionState | None:
    route_count = left_indices.shape[0]
    if route_count == 0:
        return None
    endpoints = jnp.stack((left_indices, right_indices), axis=1).reshape((-1,))
    endpoint_valid = jnp.broadcast_to(valid[:, None], (route_count, 2)).reshape((-1,))
    relation = EdgeRelation(
        jnp.arange(2 * route_count, dtype=jnp.int32),
        endpoints,
        source_size=2 * route_count,
        target_size=size,
        valid=endpoint_valid,
    )
    return RelationExecutionPlan().prepare(relation)


def _scatter_endpoints(
    left_indices: Array,
    right_indices: Array,
    left_values: Array,
    right_values: Array,
    valid: Array,
    *,
    size: int,
    accumulation: ParticleAccumulation,
    scatter: RelationExecutionState | None = None,
) -> Array:
    route_count = left_values.shape[0]
    if route_count == 0:
        return jnp.zeros((size,) + left_values.shape[1:], dtype=left_values.dtype)
    mask = valid.reshape(valid.shape + (1,) * (left_values.ndim - 1))
    zero = jnp.asarray(0.0, dtype=left_values.dtype)
    left = jnp.where(mask, left_values, zero)
    right = jnp.where(mask, right_values, zero)
    values = jnp.stack((left, right), axis=1).reshape((2 * route_count,) + left.shape[1:])
    execution = (
        _prepare_endpoint_scatter(left_indices, right_indices, valid, size=size)
        if scatter is None
        else scatter
    )
    if execution is None:
        return jnp.zeros((size,) + left_values.shape[1:], dtype=left_values.dtype)
    result, _ = execution.reduce(
        values,
        accumulation=accumulation,
        output="dense",
    )
    return result


@final
class WeilerSDFBoundaryState(StrictModule):
    """Per-particle SDF wall geometry for Weiler (2018) 4-point tangential stencil."""

    distance: Array
    normal: Array
    wall_velocity: Array
    wall_viscosity: Array | None
    wall_volume: Array | None
    boundary_viscosity_factor: float = eqx.field(static=True)

    def __init__(
        self,
        distance: ArrayLike,
        normal: ArrayLike,
        wall_velocity: ArrayLike,
        /,
        *,
        wall_viscosity: ArrayLike | None = None,
        wall_volume: ArrayLike | None = None,
        boundary_viscosity_factor: float = 1.0,
    ) -> None:
        dist = jnp.asarray(distance)
        if not jnp.issubdtype(dist.dtype, jnp.inexact):
            dist = dist.astype(jnp.float64)
        norm = jnp.asarray(normal, dtype=dist.dtype)
        wvel = jnp.asarray(wall_velocity, dtype=dist.dtype)
        if dist.ndim != 1:
            raise ValueError("SDF wall distance must have shape (particles,).")
        count = dist.shape[0]
        if norm.ndim != 2 or norm.shape[0] != count or norm.shape[1] not in (1, 2, 3):
            raise ValueError("SDF wall normal must have shape (particles, dimension).")
        if wvel.shape != norm.shape:
            raise ValueError("SDF wall_velocity must match wall normal shape.")
        wmu = (
            None
            if wall_viscosity is None
            else jnp.asarray(wall_viscosity, dtype=dist.dtype)
        )
        if wmu is not None and wmu.shape != (count,):
            raise ValueError("wall_viscosity must have shape (particles,).")
        wvol = None if wall_volume is None else jnp.asarray(wall_volume, dtype=dist.dtype)
        if wvol is not None and wvol.shape != (count,):
            raise ValueError("wall_volume must have shape (particles,).")
        factor = _validate_positive_finite(
            boundary_viscosity_factor, "boundary_viscosity_factor"
        )
        self.distance = dist
        self.normal = norm
        self.wall_velocity = wvel
        self.wall_viscosity = wmu
        self.wall_volume = wvol
        self.boundary_viscosity_factor = factor


def _sdf_cap_volume(
    distance_clamped: Array, support_radius: Array, dimension: int, /
) -> Array:
    dtype = distance_clamped.dtype
    if dimension == 1:
        return jnp.maximum(
            support_radius - distance_clamped, jnp.asarray(0.0, dtype=dtype)
        )
    if dimension == 2:
        ratio = distance_clamped / support_radius
        return (support_radius * support_radius) * _circular_segment_area_unit(ratio)
    pi_over_three = jnp.asarray(np.pi / 3.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    gap = jnp.maximum(support_radius - distance_clamped, jnp.asarray(0.0, dtype=dtype))
    return pi_over_three * (gap * gap) * (two * support_radius + distance_clamped)


def _weiler_sdf_boundary_blocks(
    distance: Array,
    normal: Array,
    wall_viscosity: Array,
    wall_volume: Array,
    use_explicit_volume: bool,
    masses: Array,
    safe_density: Array,
    active: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: Array,
    regularization: float,
    boundary_factor: float,
    dimension: int,
    /,
) -> Array:
    """Assemble SPD per-particle d x d blocks from Weiler 4-point tangential SDF stencil."""
    dtype = distance.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    support = kernel.support_radius(smoothing_length).astype(dtype)
    eta_sq = jnp.asarray(regularization, dtype=dtype) * (
        smoothing_length * smoothing_length
    )
    norm_sq = jnp.sum(normal * normal, axis=-1)
    norm_ok = norm_sq > zero
    unit_n = jnp.where(
        norm_ok[:, None],
        normal / jnp.sqrt(jnp.where(norm_ok, norm_sq, one))[:, None],
        zero,
    )
    near = active & norm_ok & (distance < support)
    d_eff = jnp.clip(distance, zero, support)
    volume = (
        jnp.maximum(wall_volume, zero)
        if use_explicit_volume
        else _sdf_cap_volume(d_eff, support, dimension)
    )
    a_sq = jnp.maximum(support * support - d_eff * d_eff, zero)
    eye = jnp.eye(dimension, dtype=dtype)[None, :, :]
    n_outer = contract("ni,nj->nij", unit_n, unit_n)
    tangent_proj = eye - n_outer
    dim_factor = jnp.asarray(2.0 * (dimension + 2) * boundary_factor, dtype=dtype)
    prefactor = jnp.where(
        near, dim_factor * masses * wall_viscosity * volume / safe_density, zero
    )

    if dimension == 1:
        half = jnp.asarray(0.5, dtype=dtype)
        r_s = jnp.maximum(d_eff, half * smoothing_length)
        slope = -r_s * kernel.radial_derivative(r_s, smoothing_length).astype(dtype)
        weight = jnp.where(
            near, prefactor * jnp.maximum(slope, zero) / (r_s * r_s + eta_sq), zero
        )
        return weight[:, None, None] * eye

    if dimension == 2:
        # 4 symmetric tangential boundary points at +/- (1/3) a and +/- (2/3) a.
        total = jnp.zeros((distance.shape[0], 2, 2), dtype=dtype)
        for frac_sq in (1.0 / 9.0, 4.0 / 9.0):
            f_sq = jnp.asarray(frac_sq, dtype=dtype)
            dt_sq = f_sq * a_sq
            r_sq = d_eff * d_eff + dt_sq
            r_s = jnp.sqrt(
                jnp.maximum(r_sq, jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype))
            )
            slope = -r_s * kernel.radial_derivative(r_s, smoothing_length).astype(dtype)
            ring_weight = jnp.where(
                near,
                jnp.asarray(0.5, dtype=dtype)
                * prefactor
                * jnp.maximum(slope, zero)
                / (r_sq + eta_sq),
                zero,
            )
            inv_r_sq = jnp.where(
                r_sq > zero, one / jnp.where(r_sq > zero, r_sq, one), zero
            )
            tensor = (d_eff * d_eff * inv_r_sq)[:, None, None] * n_outer + (
                dt_sq * inv_r_sq
            )[:, None, None] * tangent_proj
            total = total + ring_weight[:, None, None] * tensor
        return total

    # 3D: 4 symmetric tangential points at +/- (a/2) t1, +/- (a/2) t2.
    # Exact sum over t1, t2 collapses to rotation-invariant (1/2) (I - n n^T).
    quarter = jnp.asarray(0.25, dtype=dtype)
    dt_sq = quarter * a_sq
    r_sq = d_eff * d_eff + dt_sq
    r_s = jnp.sqrt(jnp.maximum(r_sq, jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)))
    slope = -r_s * kernel.radial_derivative(r_s, smoothing_length).astype(dtype)
    weight = jnp.where(near, prefactor * jnp.maximum(slope, zero) / (r_sq + eta_sq), zero)
    inv_r_sq = jnp.where(r_sq > zero, one / jnp.where(r_sq > zero, r_sq, one), zero)
    tensor = (d_eff * d_eff * inv_r_sq)[:, None, None] * n_outer + (
        dt_sq * inv_r_sq / two
    )[:, None, None] * tangent_proj
    return weight[:, None, None] * tensor


def _weiler_operator_components(
    masses: Array,
    density: Array,
    mu: Array,
    step_size: Array,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    active: Array,
    *,
    dimension: int,
    regularization: float,
    smoothing_length: Array,
    viscosity_floor: float,
    accumulation: ParticleAccumulation,
    wall_blocks_physical: Array,
    scatter: RelationExecutionState | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Assemble mass-normalized SPD Weiler pair weights, directions, and diagonal blocks."""
    dtype = masses.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    count = masses.shape[0]
    safe_density = _validated_active_density(density, active)
    active_count = jnp.maximum(jnp.sum(active.astype(dtype)), one)
    raw_scale = jnp.sum(jnp.where(active, masses, zero)) / active_count
    mass_scale = jax.lax.stop_gradient(jnp.where(raw_scale > zero, raw_scale, one))
    normalized_mass = jnp.where(active, masses / mass_scale, one)

    pair_valid = valid & active[left_indices] & active[right_indices] & (distance > zero)
    safe_dist = jnp.where(pair_valid, distance, one)
    direction = jnp.where(pair_valid[:, None], displacement / safe_dist[:, None], zero)
    mu_clean = jnp.where(active, jnp.maximum(mu, zero), zero)
    mu_ij = _harmonic_pair_viscosity(
        mu_clean[left_indices], mu_clean[right_indices], viscosity_floor
    )
    radial = -jnp.sum(displacement * grad_w, axis=-1)
    dim_coeff = jnp.asarray(2.0 * (dimension + 2), dtype=dtype)
    eta_sq = jnp.asarray(regularization, dtype=dtype) * (
        smoothing_length * smoothing_length
    )
    denom = (
        safe_density[left_indices]
        * safe_density[right_indices]
        * (distance * distance + eta_sq)
    )
    phys_pair_weight = jnp.where(
        pair_valid,
        masses[left_indices]
        * masses[right_indices]
        * dim_coeff
        * mu_ij
        * jnp.maximum(radial, zero)
        / denom,
        zero,
    )
    scaled_pair_weight = step_size * phys_pair_weight / mass_scale
    wall_blocks = step_size * wall_blocks_physical / mass_scale

    outer = contract("ei,ej->eij", direction, direction)
    block_contrib = scaled_pair_weight[:, None, None] * outer
    pair_diag = _scatter_endpoints(
        left_indices,
        right_indices,
        block_contrib,
        block_contrib,
        pair_valid,
        size=count,
        accumulation=accumulation,
        scatter=scatter,
    )
    eye = jnp.eye(dimension, dtype=dtype)[None, :, :]
    diag_blocks = normalized_mass[:, None, None] * eye + pair_diag + wall_blocks
    diag_blocks = jnp.where(active[:, None, None], diag_blocks, eye)
    return (
        normalized_mass,
        scaled_pair_weight,
        direction,
        wall_blocks,
        diag_blocks,
        mass_scale,
    )


@final
class WeilerViscosityLinearOperator(AbstractLinearOperator):
    """Matrix-free SPD Weiler (2018) implicit viscosity operator."""

    normalized_mass: Array
    pair_weight: Array
    pair_direction: Array
    left_indices: Array
    right_indices: Array
    valid: Array
    wall_blocks: Array
    active_mask: Array
    diagonal_blocks: Array
    scatter: RelationExecutionState | None
    particle_count: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    accumulation: ParticleAccumulation = eqx.field(static=True)

    def __init__(
        self,
        normalized_mass: Array,
        pair_weight: Array,
        pair_direction: Array,
        left_indices: Array,
        right_indices: Array,
        valid: Array,
        wall_blocks: Array,
        active_mask: Array,
        diagonal_blocks: Array,
        /,
        *,
        accumulation: ParticleAccumulation = "deterministic",
        scatter: RelationExecutionState | None = None,
        operator_id: str | None = None,
    ) -> None:
        count = normalized_mass.shape[0]
        dimension = pair_direction.shape[-1]
        dtype = normalized_mass.dtype
        space = ArraySpace((count, dimension), dtype=dtype)
        self.source = space
        self.target = space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={"positive_definite": "construction"},
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.normalized_mass = normalized_mass
        self.pair_weight = pair_weight
        self.pair_direction = pair_direction
        self.left_indices = left_indices
        self.right_indices = right_indices
        self.valid = valid
        self.wall_blocks = wall_blocks
        self.active_mask = active_mask
        self.diagonal_blocks = diagonal_blocks
        self.scatter = (
            _prepare_endpoint_scatter(left_indices, right_indices, valid, size=count)
            if scatter is None
            else scatter
        )
        self.particle_count = count
        self.dimension = dimension
        self.accumulation = accumulation
        self.operator_id = (
            canonical_fingerprint(
                {
                    "kind": "weiler-viscosity-linear-operator",
                    "particle_count": count,
                    "dimension": dimension,
                    "dtype": str(dtype),
                    "accumulation": accumulation,
                }
            )
            if operator_id is None
            else str(operator_id)
        )

    def _apply(self, velocity: Array) -> Array:
        zero = jnp.asarray(0.0, dtype=velocity.dtype)
        v_active = jnp.where(self.active_mask[:, None], velocity, zero)
        dv = v_active[self.left_indices] - v_active[self.right_indices]
        proj = jnp.sum(dv * self.pair_direction, axis=-1)
        pair_exchange = jnp.where(
            self.valid[:, None],
            (self.pair_weight * proj)[:, None] * self.pair_direction,
            zero,
        )
        pair_term = _scatter_endpoints(
            self.left_indices,
            self.right_indices,
            pair_exchange,
            -pair_exchange,
            self.valid,
            size=self.particle_count,
            accumulation=self.accumulation,
            scatter=self.scatter,
        )
        wall_term = contract("nij,nj->ni", self.wall_blocks, v_active)
        result = self.normalized_mass[:, None] * velocity + pair_term + wall_term
        return jnp.where(self.active_mask[:, None], result, velocity)

    def mv(self, vector: PyTree[Any], /) -> Array:
        validated = jnp.asarray(self.source.validate(vector))
        return self._apply(validated)

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        return self.mv(vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        return self.mv(vector)

    def _assemble_diagonal(self, /) -> Array:
        return jnp.diagonal(self.diagonal_blocks, axis1=-2, axis2=-1)

    def _materialize(self, /) -> Array:
        size = self.particle_count * self.dimension
        eye = jnp.eye(size, dtype=self.normalized_mass.dtype)

        def column(unit: Array) -> Array:
            return self._apply(
                unit.reshape((self.particle_count, self.dimension))
            ).reshape((size,))

        return jax.vmap(column)(eye).T


@final
class BlockJacobiViscosityPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Exact per-particle d x d block-Jacobi preconditioner via solve_small_linear."""

    diagonal_blocks: Array
    solve_plan: SmallLinearSolvePlan

    def __init__(
        self,
        diagonal_blocks: ArrayLike,
        /,
        *,
        refinement_iterations: int = 1,
        preconditioner_id: str | None = None,
    ) -> None:
        blocks = jnp.asarray(diagonal_blocks)
        if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2]:
            raise ValueError("diagonal_blocks must have shape (particles, d, d).")
        count, dimension, _ = blocks.shape
        if dimension not in (1, 2, 3):
            raise ValueError(
                "BlockJacobiViscosityPreconditioner supports dimensions 1, 2, and 3."
            )
        space = ArraySpace((count, dimension), dtype=blocks.dtype)
        self.space = space
        self.diagonal_blocks = blocks
        self.solve_plan = SmallLinearSolvePlan(
            dimension, refinement_iterations=refinement_iterations
        )
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={"positive_definite": "construction"},
        )
        self.preconditioner_id = (
            canonical_fingerprint(
                {
                    "kind": "block-jacobi-viscosity-preconditioner",
                    "particle_count": count,
                    "dimension": dimension,
                    "dtype": str(blocks.dtype),
                    "solve_plan": self.solve_plan.plan_id,
                }
            )
            if preconditioner_id is None
            else str(preconditioner_id)
        )

    @classmethod
    def from_operator(
        cls,
        operator: WeilerViscosityLinearOperator,
        /,
        *,
        refinement_iterations: int = 1,
    ) -> BlockJacobiViscosityPreconditioner:
        """Build the exact d x d block-Jacobi preconditioner from a Weiler operator."""
        if not isinstance(operator, WeilerViscosityLinearOperator):
            raise TypeError("operator must be a WeilerViscosityLinearOperator.")
        return cls(
            operator.diagonal_blocks,
            refinement_iterations=refinement_iterations,
        )

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        validated = jnp.asarray(self.space.validate(residual))
        result = solve_small_linear(self.solve_plan, self.diagonal_blocks, validated)
        return jnp.where(result.successful[:, None], result.value, validated)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        if not self.space.compatible(setup_operator.source):
            raise ValueError("Preconditioner space must match setup operator source.")
        itemsize = self.diagonal_blocks.dtype.itemsize
        return PreconditionerCostEstimate(
            component=self.preconditioner_id,
            storage_bytes=self.diagonal_blocks.size * itemsize,
            apply_workspace_bytes_per_rhs=2 * self.space.size * itemsize,
            reason="per-particle d x d diagonal blocks solved via solve_small_linear",
        )


def _weiler_linear_solve_policy(
    operator: WeilerViscosityLinearOperator,
    *,
    solver: ImplicitViscositySolverKind,
    use_block_jacobi: bool,
    relative_tolerance: float,
    absolute_tolerance: float,
    maximum_iterations: int,
    gmres_restart: int,
) -> LinearSolvePolicy:
    preconditioning = (
        PreconditioningPolicy(BlockJacobiViscosityPreconditioner.from_operator(operator))
        if use_block_jacobi
        else None
    )
    tolerance = TolerancePolicy(
        relative=relative_tolerance,
        absolute=absolute_tolerance,
        max_steps=maximum_iterations,
    )
    match solver:
        case "cg":
            method = PCG() if use_block_jacobi else ConjugateGradient()
        case "gmres":
            method = GMRES(restart=min(max(operator.source.size, 1), gmres_restart))
        case _:
            assert_never(solver)
    return LinearSolvePolicy(
        method,
        preconditioning=preconditioning,
        tolerance=tolerance,
        differentiation=DifferentiationPolicy("none"),
        failure=FailurePolicy("status"),
    )


def _assemble_weiler_system(
    v_star: Array,
    mu: Array,
    density: Array,
    step_size: Array,
    masses: Array,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    wall_distance: Array,
    wall_normal: Array,
    wall_velocity: Array,
    wall_viscosity: Array,
    wall_volume: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    active: Array,
    *,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: Array,
    dimension: int,
    regularization: float,
    viscosity_floor: float,
    has_wall: bool,
    use_explicit_wall_viscosity: bool,
    use_explicit_wall_volume: bool,
    boundary_viscosity_factor: float,
    accumulation: ParticleAccumulation,
) -> tuple[WeilerViscosityLinearOperator, Array]:
    dtype = v_star.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    count = v_star.shape[0]
    safe_density = _validated_active_density(density, active)
    if has_wall:
        w_mu = wall_viscosity if use_explicit_wall_viscosity else mu
        wall_blocks_phys = _weiler_sdf_boundary_blocks(
            wall_distance,
            wall_normal,
            jnp.maximum(w_mu, zero),
            wall_volume,
            use_explicit_wall_volume,
            masses,
            safe_density,
            active,
            kernel,
            smoothing_length,
            regularization,
            boundary_viscosity_factor,
            dimension,
        )
    else:
        wall_blocks_phys = jnp.zeros((count, dimension, dimension), dtype=dtype)
    scatter = _prepare_endpoint_scatter(left_indices, right_indices, valid, size=count)
    (
        norm_mass,
        pair_weight,
        direction,
        wall_blocks,
        diag_blocks,
        _,
    ) = _weiler_operator_components(
        masses,
        density,
        mu,
        step_size,
        displacement,
        distance,
        grad_w,
        left_indices,
        right_indices,
        valid,
        active,
        dimension=dimension,
        regularization=regularization,
        smoothing_length=smoothing_length,
        viscosity_floor=viscosity_floor,
        accumulation=accumulation,
        wall_blocks_physical=wall_blocks_phys,
        scatter=scatter,
    )
    operator = WeilerViscosityLinearOperator(
        norm_mass,
        pair_weight,
        direction,
        left_indices,
        right_indices,
        valid,
        wall_blocks,
        active,
        diag_blocks,
        accumulation=accumulation,
        scatter=scatter,
    )
    rhs = norm_mass[:, None] * v_star
    if has_wall:
        rhs = rhs + contract("nij,nj->ni", wall_blocks, wall_velocity)
    rhs = jnp.where(active[:, None], rhs, v_star)
    return operator, rhs


# Clean custom_vjp wrapper with all traced arrays preceding static nondiff_argnums.
@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33),
)
def _solve_weiler_implicit(
    v_star: Array,
    mu: Array,
    density: Array,
    step_size: Array,
    masses: Array,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    smoothing_length: Array,
    initial_guess: Array,
    wall_distance: Array,
    wall_normal: Array,
    wall_velocity: Array,
    wall_viscosity: Array,
    wall_volume: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    active: Array,
    # Static non-differentiable configuration (19..33):
    kernel: AbstractSPHSmoothingKernel,
    dimension: int,
    regularization: float,
    viscosity_floor: float,
    has_wall: bool,
    use_explicit_wall_viscosity: bool,
    use_explicit_wall_volume: bool,
    boundary_viscosity_factor: float,
    solver: ImplicitViscositySolverKind,
    use_block_jacobi: bool,
    relative_tolerance: float,
    absolute_tolerance: float,
    maximum_iterations: int,
    gmres_restart: int,
    accumulation: ParticleAccumulation,
) -> tuple[Array, Array, Array, Array, Array]:
    operator, rhs = _assemble_weiler_system(
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
        left_indices,
        right_indices,
        valid,
        active,
        kernel=kernel,
        smoothing_length=smoothing_length,
        dimension=dimension,
        regularization=regularization,
        viscosity_floor=viscosity_floor,
        has_wall=has_wall,
        use_explicit_wall_viscosity=use_explicit_wall_viscosity,
        use_explicit_wall_volume=use_explicit_wall_volume,
        boundary_viscosity_factor=boundary_viscosity_factor,
        accumulation=accumulation,
    )
    policy = _weiler_linear_solve_policy(
        operator,
        solver=solver,
        use_block_jacobi=use_block_jacobi,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        maximum_iterations=maximum_iterations,
        gmres_restart=gmres_restart,
    )
    result = solve(
        LinearSystem(operator),
        rhs,
        policy=policy,
        initial_guess=initial_guess,
    )
    return (
        jnp.asarray(result.value, dtype=v_star.dtype),
        result.diagnostics.iterations,
        result.diagnostics.residual_norm,
        result.diagnostics.converged,
        result.successful,
    )


def _solve_weiler_implicit_fwd(
    v_star: Array,
    mu: Array,
    density: Array,
    step_size: Array,
    masses: Array,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    smoothing_length: Array,
    initial_guess: Array,
    wall_distance: Array,
    wall_normal: Array,
    wall_velocity: Array,
    wall_viscosity: Array,
    wall_volume: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    active: Array,
    kernel: AbstractSPHSmoothingKernel,
    dimension: int,
    regularization: float,
    viscosity_floor: float,
    has_wall: bool,
    use_explicit_wall_viscosity: bool,
    use_explicit_wall_volume: bool,
    boundary_viscosity_factor: float,
    solver: ImplicitViscositySolverKind,
    use_block_jacobi: bool,
    relative_tolerance: float,
    absolute_tolerance: float,
    maximum_iterations: int,
    gmres_restart: int,
    accumulation: ParticleAccumulation,
) -> tuple[tuple[Array, Array, Array, Array, Array], tuple[Array, ...]]:
    outputs = _solve_weiler_implicit(
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        smoothing_length,
        initial_guess,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
        left_indices,
        right_indices,
        valid,
        active,
        kernel,
        dimension,
        regularization,
        viscosity_floor,
        has_wall,
        use_explicit_wall_viscosity,
        use_explicit_wall_volume,
        boundary_viscosity_factor,
        solver,
        use_block_jacobi,
        relative_tolerance,
        absolute_tolerance,
        maximum_iterations,
        gmres_restart,
        accumulation,
    )
    v_sol = outputs[0]
    residuals = (
        v_sol,
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        smoothing_length,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
        left_indices,
        right_indices,
        valid,
        active,
    )
    return outputs, residuals


def _solve_weiler_implicit_bwd(
    kernel: AbstractSPHSmoothingKernel,
    dimension: int,
    regularization: float,
    viscosity_floor: float,
    has_wall: bool,
    use_explicit_wall_viscosity: bool,
    use_explicit_wall_volume: bool,
    boundary_viscosity_factor: float,
    solver: ImplicitViscositySolverKind,
    use_block_jacobi: bool,
    relative_tolerance: float,
    absolute_tolerance: float,
    maximum_iterations: int,
    gmres_restart: int,
    accumulation: ParticleAccumulation,
    residuals: tuple[Array, ...],
    cotangents: tuple[Any, ...],
) -> tuple[Array | None, ...]:
    """Implicit-function-theorem reverse-mode derivative without unrolling CG."""
    (
        v_sol,
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        smoothing_length,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
        left_indices,
        right_indices,
        valid,
        active,
    ) = residuals
    ct_v = jnp.asarray(cotangents[0], dtype=v_star.dtype)

    operator, _ = _assemble_weiler_system(
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
        left_indices,
        right_indices,
        valid,
        active,
        kernel=kernel,
        smoothing_length=smoothing_length,
        dimension=dimension,
        regularization=regularization,
        viscosity_floor=viscosity_floor,
        has_wall=has_wall,
        use_explicit_wall_viscosity=use_explicit_wall_viscosity,
        use_explicit_wall_volume=use_explicit_wall_volume,
        boundary_viscosity_factor=boundary_viscosity_factor,
        accumulation=accumulation,
    )
    policy = _weiler_linear_solve_policy(
        operator,
        solver=solver,
        use_block_jacobi=use_block_jacobi,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        maximum_iterations=maximum_iterations,
        gmres_restart=gmres_restart,
    )
    # Operator A is SPD (A^T = A): solve A * adjoint = ct_v once.
    adjoint_result = solve(LinearSystem(operator), ct_v, policy=policy)
    adjoint = eqx.error_if(
        jnp.asarray(adjoint_result.value, dtype=v_star.dtype),
        ~adjoint_result.successful,
        "ImplicitWeilerViscosityPlan adjoint Krylov solve failed to converge.",
    )
    fixed_v = jax.lax.stop_gradient(v_sol)

    def residual_map(
        v_star_: Array,
        mu_: Array,
        density_: Array,
        step_size_: Array,
        masses_: Array,
        displacement_: Array,
        distance_: Array,
        grad_w_: Array,
        smoothing_length_: Array,
        wall_distance_: Array,
        wall_normal_: Array,
        wall_velocity_: Array,
        wall_viscosity_: Array,
        wall_volume_: Array,
    ) -> Array:
        op_, rhs_ = _assemble_weiler_system(
            v_star_,
            mu_,
            density_,
            step_size_,
            masses_,
            displacement_,
            distance_,
            grad_w_,
            wall_distance_,
            wall_normal_,
            wall_velocity_,
            wall_viscosity_,
            wall_volume_,
            left_indices,
            right_indices,
            valid,
            active,
            kernel=kernel,
            smoothing_length=smoothing_length_,
            dimension=dimension,
            regularization=regularization,
            viscosity_floor=viscosity_floor,
            has_wall=has_wall,
            use_explicit_wall_viscosity=use_explicit_wall_viscosity,
            use_explicit_wall_volume=use_explicit_wall_volume,
            boundary_viscosity_factor=boundary_viscosity_factor,
            accumulation=accumulation,
        )
        return rhs_ - op_.mv(fixed_v)

    _, vjp_fn = jax.vjp(
        residual_map,
        v_star,
        mu,
        density,
        step_size,
        masses,
        displacement,
        distance,
        grad_w,
        smoothing_length,
        wall_distance,
        wall_normal,
        wall_velocity,
        wall_viscosity,
        wall_volume,
    )
    (
        ct_v_star,
        ct_mu,
        ct_density,
        ct_step_size,
        ct_masses,
        ct_displacement,
        ct_distance,
        ct_grad_w,
        ct_smoothing_length,
        ct_wall_distance,
        ct_wall_normal,
        ct_wall_velocity,
        ct_wall_viscosity,
        ct_wall_volume,
    ) = vjp_fn(adjoint)
    zero_guess = jnp.zeros_like(v_star)
    return (
        ct_v_star,
        ct_mu,
        ct_density,
        ct_step_size,
        ct_masses,
        ct_displacement,
        ct_distance,
        ct_grad_w,
        ct_smoothing_length,
        zero_guess,
        ct_wall_distance,
        ct_wall_normal,
        ct_wall_velocity,
        ct_wall_viscosity,
        ct_wall_volume,
        None,
        None,
        None,
        None,
    )


_solve_weiler_implicit.defvjp(_solve_weiler_implicit_fwd, _solve_weiler_implicit_bwd)


def _weiler_conservative_force(
    v_next: Array,
    mu: Array,
    density: Array,
    masses: Array,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    wall_distance: Array,
    wall_normal: Array,
    wall_velocity: Array,
    wall_viscosity: Array,
    wall_volume: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    active: Array,
    *,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: Array,
    dimension: int,
    regularization: float,
    viscosity_floor: float,
    has_wall: bool,
    use_explicit_wall_viscosity: bool,
    use_explicit_wall_volume: bool,
    boundary_viscosity_factor: float,
    accumulation: ParticleAccumulation,
) -> tuple[Array, Array, Array]:
    """Evaluate exact pairwise conservative force and internal viscous dissipation terms."""
    dtype = v_next.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    count = v_next.shape[0]
    safe_density = _validated_active_density(density, active)
    pair_valid = valid & active[left_indices] & active[right_indices] & (distance > zero)
    safe_dist = jnp.where(pair_valid, distance, one)
    direction = jnp.where(pair_valid[:, None], displacement / safe_dist[:, None], zero)
    mu_clean = jnp.where(active, jnp.maximum(mu, zero), zero)
    mu_ij = _harmonic_pair_viscosity(
        mu_clean[left_indices], mu_clean[right_indices], viscosity_floor
    )
    radial = -jnp.sum(displacement * grad_w, axis=-1)
    dim_coeff = jnp.asarray(2.0 * (dimension + 2), dtype=dtype)
    eta_sq = jnp.asarray(regularization, dtype=dtype) * (
        smoothing_length * smoothing_length
    )
    denom = (
        safe_density[left_indices]
        * safe_density[right_indices]
        * (distance * distance + eta_sq)
    )
    phys_weight = jnp.where(
        pair_valid,
        masses[left_indices]
        * masses[right_indices]
        * dim_coeff
        * mu_ij
        * jnp.maximum(radial, zero)
        / denom,
        zero,
    )
    v_active = jnp.where(active[:, None], v_next, zero)
    dv = v_active[left_indices] - v_active[right_indices]
    proj = jnp.sum(dv * direction, axis=-1)
    pair_force = -jnp.where(
        pair_valid[:, None],
        (phys_weight * proj)[:, None] * direction,
        zero,
    )
    pair_dissipation = jnp.where(pair_valid, phys_weight * proj * proj, zero)
    fluid_force = _scatter_endpoints(
        left_indices,
        right_indices,
        pair_force,
        -pair_force,
        pair_valid,
        size=count,
        accumulation=accumulation,
    )
    if not has_wall:
        return (
            jnp.where(active[:, None], fluid_force, zero),
            pair_dissipation,
            jnp.zeros((count,), dtype=dtype),
        )
    w_mu = wall_viscosity if use_explicit_wall_viscosity else mu
    wall_blocks = _weiler_sdf_boundary_blocks(
        wall_distance,
        wall_normal,
        jnp.maximum(w_mu, zero),
        wall_volume,
        use_explicit_wall_volume,
        masses,
        safe_density,
        active,
        kernel,
        smoothing_length,
        regularization,
        boundary_viscosity_factor,
        dimension,
    )
    v_rel = v_active - wall_velocity
    wall_drag = contract("nij,nj->ni", wall_blocks, v_rel)
    wall_force = -wall_drag
    wall_dissipation = jnp.where(active, jnp.sum(v_rel * wall_drag, axis=-1), zero)
    return (
        jnp.where(active[:, None], fluid_force + wall_force, zero),
        pair_dissipation,
        wall_dissipation,
    )


def _unpack_weiler_boundary(
    boundary: WeilerSDFBoundaryState | None,
    count: int,
    dimension: int,
    dtype: DTypeLike,
    /,
) -> tuple[Array, Array, Array, Array, Array, bool, bool, bool, float]:
    if boundary is not None and not isinstance(boundary, WeilerSDFBoundaryState):
        raise TypeError("boundary must be a WeilerSDFBoundaryState or None.")
    if boundary is None:
        return (
            jnp.zeros((count,), dtype=dtype),
            jnp.zeros((count, dimension), dtype=dtype),
            jnp.zeros((count, dimension), dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
            False,
            False,
            False,
            1.0,
        )
    if boundary.normal.shape != (count, dimension):
        raise ValueError("boundary geometry must match particle count and dimension.")
    return (
        boundary.distance.astype(dtype),
        boundary.normal.astype(dtype),
        boundary.wall_velocity.astype(dtype),
        jnp.zeros((count,), dtype=dtype)
        if boundary.wall_viscosity is None
        else boundary.wall_viscosity.astype(dtype),
        jnp.zeros((count,), dtype=dtype)
        if boundary.wall_volume is None
        else boundary.wall_volume.astype(dtype),
        True,
        boundary.wall_viscosity is not None,
        boundary.wall_volume is not None,
        boundary.boundary_viscosity_factor,
    )


@final
class ImplicitWeilerViscosityResult(StrictModule):
    """Solution, effective force, dissipation, and Krylov evidence for Weiler viscosity."""

    velocity: Array
    force: Array
    apparent_viscosity: Array
    dissipation_rate: Array
    iterations: Array
    residual_norm: Array
    converged: Array
    successful: Array


@final
class ImplicitWeilerViscosityPlan(AbstractSPHViscosityPlan):
    """Weiler et al. (2018) SPD matrix-free implicit viscosity solver with Block-Jacobi PCG."""

    dynamic_viscosity: float | None = eqx.field(static=True)
    law: GeneralizedNewtonianLaw | MuILaw | None
    regularization: float = eqx.field(static=True)
    viscosity_floor: float = eqx.field(static=True)
    maximum_viscosity_pa_s: float | None = eqx.field(static=True)
    solver: ImplicitViscositySolverKind = eqx.field(static=True)
    use_block_jacobi: bool = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    gmres_restart: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        dynamic_viscosity: float | None = None,
        law: GeneralizedNewtonianLaw | MuILaw | None = None,
        regularization: float = 0.01,
        viscosity_floor: float = 1e-30,
        maximum_viscosity_pa_s: float | None = None,
        solver: ImplicitViscositySolverKind = "cg",
        use_block_jacobi: bool = True,
        relative_tolerance: float = 1e-10,
        absolute_tolerance: float = 1e-12,
        maximum_iterations: int = 200,
        gmres_restart: int = 30,
        plan_id: str | None = None,
    ) -> None:
        if dynamic_viscosity is not None and law is not None:
            raise ValueError("Supply either dynamic_viscosity or law, not both.")
        if law is not None and not isinstance(law, (GeneralizedNewtonianLaw, MuILaw)):
            raise TypeError("law must be a GeneralizedNewtonianLaw, MuILaw, or None.")
        mu_const = (
            None
            if dynamic_viscosity is None
            else _validate_nonnegative_finite(dynamic_viscosity, "dynamic_viscosity")
        )
        reg = _validate_positive_finite(regularization, "regularization")
        floor = _validate_positive_finite(viscosity_floor, "viscosity_floor")
        cap = (
            None
            if maximum_viscosity_pa_s is None
            else _validate_positive_finite(
                maximum_viscosity_pa_s, "maximum_viscosity_pa_s"
            )
        )
        solver_ = parse(solver, ImplicitViscositySolverKind, "solver")
        rtol = _validate_nonnegative_finite(relative_tolerance, "relative_tolerance")
        atol = _validate_nonnegative_finite(absolute_tolerance, "absolute_tolerance")
        if (
            isinstance(maximum_iterations, bool)
            or not isinstance(maximum_iterations, int)
            or maximum_iterations < 1
        ):
            raise ValueError("maximum_iterations must be a positive integer.")
        if (
            isinstance(gmres_restart, bool)
            or not isinstance(gmres_restart, int)
            or gmres_restart < 1
        ):
            raise ValueError("gmres_restart must be a positive integer.")
        generated = canonical_fingerprint(
            {
                "kind": "implicit-weiler-viscosity-plan",
                "dynamic_viscosity": mu_const,
                "law": None if law is None else law.law_id,
                "regularization": reg,
                "viscosity_floor": floor,
                "maximum_viscosity_pa_s": cap,
                "solver": solver_,
                "use_block_jacobi": bool(use_block_jacobi),
                "relative_tolerance": rtol,
                "absolute_tolerance": atol,
                "maximum_iterations": maximum_iterations,
                "gmres_restart": gmres_restart,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.dynamic_viscosity = mu_const
        self.law = law
        self.regularization = reg
        self.viscosity_floor = floor
        self.maximum_viscosity_pa_s = cap
        self.solver = solver_
        self.use_block_jacobi = bool(use_block_jacobi)
        self.relative_tolerance = rtol
        self.absolute_tolerance = atol
        self.maximum_iterations = maximum_iterations
        self.gmres_restart = gmres_restart
        self.plan_id = identifier

    def _resolve_viscosity(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity_star: Array,
        density: Array,
        grad_w: Array,
        valid: Array,
        dynamic_viscosity: ArrayLike | None,
        correction: SPHFirstOrderCorrectionState | None,
        pressure: ArrayLike | None,
        mu_i_parameters: MuIParameters | None,
        execution: ParticleExecutionPolicy,
        precision: ParticlePrecisionPolicy,
    ) -> Array:
        dtype = velocity_star.dtype
        count = particles.capacity
        if dynamic_viscosity is not None:
            mu = jnp.asarray(dynamic_viscosity, dtype=dtype)
            if mu.shape == ():
                return jnp.broadcast_to(mu, (count,))
            if mu.shape != (count,):
                raise ValueError(
                    "dynamic_viscosity must be scalar or shape (particles,)."
                )
            return mu
        if self.law is not None:
            kinematics = sph_velocity_gradient(
                particles,
                pairs,
                geometry,
                velocity_star,
                density,
                kernel_gradient=grad_w,
                physical_pairs=valid,
                correction=correction,
                execution=execution,
                precision=precision,
            )
            return _evaluate_rheology_viscosity(
                self.law,
                kinematics.shear_rate.astype(dtype),
                pressure=pressure,
                mu_i_parameters=mu_i_parameters,
                maximum_viscosity_pa_s=self.maximum_viscosity_pa_s,
            )
        if self.dynamic_viscosity is not None:
            return jnp.full((count,), self.dynamic_viscosity, dtype=dtype)
        raise ValueError(
            "ImplicitWeilerViscosityPlan requires dynamic_viscosity or a rheology law."
        )

    def build_operator(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity_star: ArrayLike,
        density: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        dynamic_viscosity: ArrayLike | None = None,
        correction: SPHFirstOrderCorrectionState | None = None,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
        boundary: WeilerSDFBoundaryState | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> tuple[WeilerViscosityLinearOperator, Array]:
        """Build the SPD matrix-free Weiler operator and RHS vector."""
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        v_star = precision_.evaluation(velocity_star)
        density_ = precision_.evaluation(density)
        masses_ = precision_.evaluation(particles.safe_masses)
        dtype = v_star.dtype
        dt = jnp.asarray(step_size, dtype=dtype)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, h, physical_pairs, None, precision_
        )
        mu = self._resolve_viscosity(
            particles,
            pairs,
            geometry,
            v_star,
            density_,
            grad_w,
            valid,
            dynamic_viscosity,
            correction,
            pressure,
            mu_i_parameters,
            execution_,
            precision_,
        )
        count = particles.capacity
        dimension = particles.ambient_dimension
        (
            wall_distance,
            wall_normal,
            wall_velocity,
            wall_viscosity,
            wall_volume,
            has_wall,
            use_explicit_wall_viscosity,
            use_explicit_wall_volume,
            boundary_factor,
        ) = _unpack_weiler_boundary(boundary, count, dimension, dtype)
        return _assemble_weiler_system(
            v_star,
            mu,
            density_,
            dt,
            masses_,
            precision_.evaluation(geometry.displacement),
            precision_.evaluation(geometry.distance),
            grad_w,
            wall_distance,
            wall_normal,
            wall_velocity,
            wall_viscosity,
            wall_volume,
            pairs.left_indices,
            pairs.right_indices,
            valid,
            particles.active_mask,
            kernel=kernel,
            smoothing_length=h,
            dimension=dimension,
            regularization=self.regularization,
            viscosity_floor=self.viscosity_floor,
            has_wall=has_wall,
            use_explicit_wall_viscosity=use_explicit_wall_viscosity,
            use_explicit_wall_volume=use_explicit_wall_volume,
            boundary_viscosity_factor=boundary_factor,
            accumulation=execution_.accumulation,
        )

    def solve(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity_star: ArrayLike,
        density: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        dynamic_viscosity: ArrayLike | None = None,
        correction: SPHFirstOrderCorrectionState | None = None,
        pressure: ArrayLike | None = None,
        mu_i_parameters: MuIParameters | None = None,
        boundary: WeilerSDFBoundaryState | None = None,
        initial_guess: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> ImplicitWeilerViscosityResult:
        """Solve (M + dt * (K + B_w)) v^{n+1} = M v^* + dt * B_w v_w with IFT AD."""
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        v_star = precision_.evaluation(velocity_star)
        density_ = precision_.evaluation(density)
        masses_ = precision_.evaluation(particles.safe_masses)
        dtype = v_star.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt <= zero),
            "step_size must be finite and positive.",
        )
        h = jnp.asarray(smoothing_length, dtype=dtype)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, h, physical_pairs, None, precision_
        )
        mu = self._resolve_viscosity(
            particles,
            pairs,
            geometry,
            v_star,
            density_,
            grad_w,
            valid,
            dynamic_viscosity,
            correction,
            pressure,
            mu_i_parameters,
            execution_,
            precision_,
        )
        count = particles.capacity
        dimension = particles.ambient_dimension
        (
            wall_distance,
            wall_normal,
            wall_velocity,
            wall_viscosity,
            wall_volume,
            has_wall,
            use_explicit_wall_viscosity,
            use_explicit_wall_volume,
            boundary_factor,
        ) = _unpack_weiler_boundary(boundary, count, dimension, dtype)
        guess = v_star if initial_guess is None else precision_.evaluation(initial_guess)
        if guess.shape != v_star.shape:
            raise ValueError("initial_guess must match velocity_star shape.")
        v_next, iterations, residual_norm, converged, successful = _solve_weiler_implicit(
            v_star,
            mu,
            density_,
            dt,
            masses_,
            precision_.evaluation(geometry.displacement),
            precision_.evaluation(geometry.distance),
            grad_w,
            h,
            guess,
            wall_distance,
            wall_normal,
            wall_velocity,
            wall_viscosity,
            wall_volume,
            pairs.left_indices,
            pairs.right_indices,
            valid,
            particles.active_mask,
            kernel,
            dimension,
            self.regularization,
            self.viscosity_floor,
            has_wall,
            use_explicit_wall_viscosity,
            use_explicit_wall_volume,
            boundary_factor,
            self.solver,
            self.use_block_jacobi,
            self.relative_tolerance,
            self.absolute_tolerance,
            self.maximum_iterations,
            self.gmres_restart,
            execution_.accumulation,
        )
        active = particles.active_mask
        force, pair_dissipation, wall_dissipation = _weiler_conservative_force(
            v_next,
            mu,
            density_,
            masses_,
            precision_.evaluation(geometry.displacement),
            precision_.evaluation(geometry.distance),
            grad_w,
            wall_distance,
            wall_normal,
            wall_velocity,
            wall_viscosity,
            wall_volume,
            pairs.left_indices,
            pairs.right_indices,
            valid,
            active,
            kernel=kernel,
            smoothing_length=h,
            dimension=dimension,
            regularization=self.regularization,
            viscosity_floor=self.viscosity_floor,
            has_wall=has_wall,
            use_explicit_wall_viscosity=use_explicit_wall_viscosity,
            use_explicit_wall_volume=use_explicit_wall_volume,
            boundary_viscosity_factor=boundary_factor,
            accumulation=execution_.accumulation,
        )
        dissipation_rate = compensated_sum(
            precision_.certification(pair_dissipation)
        ) + compensated_sum(precision_.certification(wall_dissipation))
        return ImplicitWeilerViscosityResult(
            velocity=precision_.output(v_next),
            force=precision_.output(force),
            apparent_viscosity=precision_.output(mu),
            dissipation_rate=dissipation_rate,
            iterations=iterations,
            residual_norm=precision_.certification(residual_norm),
            converged=converged,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Micropolar SPH (Bender et al. 2017) with Exact Angular Momentum Conservation
# ---------------------------------------------------------------------------


@final
class MicropolarSPHResult(StrictModule):
    """Coupled translational force, spin torque, accelerations, and balance evidence."""

    force: Array
    torque: Array
    linear_acceleration: Array
    angular_acceleration: Array
    dissipation_rate: Array
    positive_power_defect: Array
    net_force: Array
    net_total_torque: Array


def _spin_cross_displacement(
    spin_avg: Array, displacement: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        return jnp.stack(
            (-spin_avg * displacement[:, 1], spin_avg * displacement[:, 0]),
            axis=-1,
        )
    return jnp.cross(spin_avg, displacement)


def _displacement_cross_force(
    displacement: Array, force: Array, dimension: int, /
) -> Array:
    if dimension == 2:
        return displacement[:, 0] * force[:, 1] - displacement[:, 1] * force[:, 0]
    return jnp.cross(displacement, force)


@final
class MicropolarSPHPlan(StrictModule, NonTrainableState):
    """Bender et al. (2017) micropolar SPH with exact linear & total angular momentum."""

    vortex_viscosity: float = eqx.field(static=True)
    spin_viscosity: float = eqx.field(static=True)
    micro_inertia: float = eqx.field(static=True)
    kinematic_viscosity: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        vortex_viscosity: float,
        spin_viscosity: float = 0.0,
        micro_inertia: float = 1.0,
        kinematic_viscosity: float = 0.0,
        regularization: float = 0.01,
        plan_id: str | None = None,
    ) -> None:
        nu_r = _validate_nonnegative_finite(vortex_viscosity, "vortex_viscosity")
        nu_s = _validate_nonnegative_finite(spin_viscosity, "spin_viscosity")
        j_micro = _validate_positive_finite(micro_inertia, "micro_inertia")
        nu = _validate_nonnegative_finite(kinematic_viscosity, "kinematic_viscosity")
        reg = _validate_positive_finite(regularization, "regularization")
        generated = canonical_fingerprint(
            {
                "kind": "micropolar-sph-plan",
                "vortex_viscosity": nu_r,
                "spin_viscosity": nu_s,
                "micro_inertia": j_micro,
                "kinematic_viscosity": nu,
                "regularization": reg,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.vortex_viscosity = nu_r
        self.spin_viscosity = nu_s
        self.micro_inertia = j_micro
        self.kinematic_viscosity = nu
        self.regularization = reg
        self.plan_id = identifier

    def total_angular_momentum(
        self,
        particles: ParticleDiscretization,
        positions: ArrayLike,
        velocity: ArrayLike,
        angular_velocity: ArrayLike,
        /,
    ) -> Array:
        """Compute total angular momentum sum_i (x_i x m_i v_i + m_i J_micro omega_i)."""
        pos = jnp.asarray(positions)
        vel = jnp.asarray(velocity, dtype=pos.dtype)
        omega = jnp.asarray(angular_velocity, dtype=pos.dtype)
        masses = particles.safe_masses.astype(pos.dtype)
        active = particles.active_mask
        dimension = particles.ambient_dimension
        if dimension not in (2, 3):
            raise ValueError("MicropolarSPHPlan supports dimensions 2 and 3.")
        zero = jnp.asarray(0.0, dtype=pos.dtype)
        j_micro = jnp.asarray(self.micro_inertia, dtype=pos.dtype)
        momentum = jnp.where(active[:, None], masses[:, None] * vel, zero)
        orbital = _displacement_cross_force(pos, momentum, dimension)
        spin_mask = active if dimension == 2 else active[:, None]
        spin_ang = jnp.where(
            spin_mask,
            (masses * j_micro if dimension == 2 else (masses * j_micro)[:, None]) * omega,
            zero,
        )
        return compensated_sum(orbital + spin_ang, axis=0)

    def kinetic_energy(
        self,
        particles: ParticleDiscretization,
        velocity: ArrayLike,
        angular_velocity: ArrayLike,
        /,
    ) -> Array:
        """Compute total translational plus rotational kinetic energy."""
        vel = jnp.asarray(velocity)
        omega = jnp.asarray(angular_velocity, dtype=vel.dtype)
        masses = particles.safe_masses.astype(vel.dtype)
        active = particles.active_mask
        dimension = particles.ambient_dimension
        half = jnp.asarray(0.5, dtype=vel.dtype)
        zero = jnp.asarray(0.0, dtype=vel.dtype)
        j_micro = jnp.asarray(self.micro_inertia, dtype=vel.dtype)
        v_sq = jnp.sum(vel * vel, axis=-1)
        omega_sq = omega * omega if dimension == 2 else jnp.sum(omega * omega, axis=-1)
        return compensated_sum(
            jnp.where(active, half * masses * (v_sq + j_micro * omega_sq), zero)
        )

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        positions: ArrayLike,
        velocity: ArrayLike,
        angular_velocity: ArrayLike,
        density: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> MicropolarSPHResult:
        """Evaluate strictly momentum-, angular-momentum-conserving micropolar rates."""
        dimension = particles.ambient_dimension
        if dimension not in (2, 3):
            raise ValueError("MicropolarSPHPlan supports dimensions 2 and 3.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        pos = precision_.evaluation(positions)
        vel = precision_.evaluation(velocity)
        omega = precision_.evaluation(angular_velocity)
        density_ = precision_.evaluation(density)
        masses_ = precision_.evaluation(particles.safe_masses)
        count = particles.capacity
        expected_omega_shape = (count,) if dimension == 2 else (count, 3)
        if pos.shape != (count, dimension) or vel.shape != (count, dimension):
            raise ValueError(
                "positions and velocity must have shape (particles, dimension)."
            )
        if omega.shape != expected_omega_shape:
            raise ValueError(
                f"angular_velocity must have shape {expected_omega_shape} in {dimension}D."
            )
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        active = particles.active_mask
        safe_density = _validated_active_density(density_, active)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, h, physical_pairs, None, precision_
        )
        left = pairs.left_indices
        right = pairs.right_indices
        distance = precision_.evaluation(geometry.distance)
        displacement = precision_.evaluation(geometry.displacement)
        valid = valid & active[left] & active[right] & (distance > zero)

        safe_dist = jnp.where(valid, distance, one)
        direction = jnp.where(valid[:, None], displacement / safe_dist[:, None], zero)
        radial = jnp.maximum(-jnp.sum(displacement * grad_w, axis=-1), zero)
        eta_sq = jnp.asarray(self.regularization, dtype=dtype) * (h * h)
        inv_rho_sum = one / safe_density[left] + one / safe_density[right]
        base_weight = jnp.where(
            valid,
            masses_[left]
            * masses_[right]
            * inv_rho_sum
            * radial
            / (distance * distance + eta_sq),
            zero,
        )

        dv = vel[left] - vel[right]
        dv_radial = jnp.sum(dv * direction, axis=-1)
        dv_tangential = dv - dv_radial[:, None] * direction

        # 1. Central shear viscosity (parallel to r_ij -> zero orbital torque).
        c_nu = (
            jnp.asarray(float(dimension + 2) * self.kinematic_viscosity, dtype=dtype)
            * base_weight
        )
        pair_force_shear = -(c_nu * dv_radial)[:, None] * direction

        # 2. Tangential Cosserat vortex coupling with exact equal-and-opposite total torque.
        spin_avg = half * (omega[left] + omega[right])
        u_tangential = dv_tangential - _spin_cross_displacement(
            spin_avg, displacement, dimension
        )
        c_r = jnp.asarray(self.vortex_viscosity, dtype=dtype) * base_weight
        pair_force_vortex = -c_r[:, None] * u_tangential
        pair_torque_vortex = -half * _displacement_cross_force(
            displacement, pair_force_vortex, dimension
        )

        # 3. Antisymmetric spin-diffusion torque.
        d_omega = omega[left] - omega[right]
        c_s = jnp.asarray(self.spin_viscosity, dtype=dtype) * base_weight
        pair_torque_spin = -c_s * d_omega if dimension == 2 else -c_s[:, None] * d_omega

        pair_force = jnp.where(valid[:, None], pair_force_shear + pair_force_vortex, zero)
        torque_mask = valid if dimension == 2 else valid[:, None]
        left_torque = jnp.where(torque_mask, pair_torque_vortex + pair_torque_spin, zero)
        right_torque = jnp.where(torque_mask, pair_torque_vortex - pair_torque_spin, zero)

        force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_force),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        torque = precision_.evaluation(
            _scatter_endpoints(
                left,
                right,
                precision_.accumulation(left_torque),
                precision_.accumulation(right_torque),
                valid,
                size=count,
                accumulation=execution_.accumulation,
            )
        )

        # Exact pair power: dv . f_ij + omega_i . t_i + omega_j . t_j <= 0.
        if dimension == 2:
            pair_power = (
                jnp.sum(dv * pair_force, axis=-1)
                + omega[left] * left_torque
                + omega[right] * right_torque
            )
        else:
            pair_power = (
                jnp.sum(dv * pair_force, axis=-1)
                + jnp.sum(omega[left] * left_torque, axis=-1)
                + jnp.sum(omega[right] * right_torque, axis=-1)
            )
        pair_power = jnp.where(valid, pair_power, zero)
        pair_power_cert = precision_.certification(pair_power)
        zero_cert = jnp.asarray(0.0, dtype=pair_power_cert.dtype)

        j_micro = jnp.asarray(self.micro_inertia, dtype=dtype)
        lin_acc = jnp.where(active[:, None], force / masses_[:, None], zero)
        ang_denom = masses_ * j_micro if dimension == 2 else (masses_ * j_micro)[:, None]
        ang_mask = active if dimension == 2 else active[:, None]
        ang_acc = jnp.where(ang_mask, torque / ang_denom, zero)

        force_cert = precision_.certification(force)
        torque_cert = precision_.certification(torque)
        pos_cert = precision_.certification(pos)
        net_force = compensated_sum(force_cert, axis=0)
        net_total_torque = compensated_sum(
            _displacement_cross_force(pos_cert, force_cert, dimension) + torque_cert,
            axis=0,
        )
        return MicropolarSPHResult(
            force=precision_.output(force),
            torque=precision_.output(torque),
            linear_acceleration=precision_.output(lin_acc),
            angular_acceleration=precision_.output(ang_acc),
            dissipation_rate=-compensated_sum(pair_power_cert),
            positive_power_defect=compensated_sum(
                jnp.maximum(pair_power_cert, zero_cert)
            ),
            net_force=net_force,
            net_total_torque=net_total_torque,
        )


__all__ = [
    "AbstractSPHViscosityPlan",
    "BlockJacobiViscosityPreconditioner",
    "DeviatoricStressDivergencePlan",
    "HarmonicApparentViscosityPlan",
    "ImplicitViscositySolverKind",
    "ImplicitWeilerViscosityPlan",
    "ImplicitWeilerViscosityResult",
    "MicropolarSPHPlan",
    "MicropolarSPHResult",
    "MorrisViscosityPlan",
    "WeilerSDFBoundaryState",
    "WeilerViscosityLinearOperator",
]
