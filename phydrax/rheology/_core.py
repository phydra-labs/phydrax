#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Generalized-Newtonian, viscoelastic, thixotropic, and yield rheology."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..qualification import CapabilityProfile, SupportTuple
from ..typing import parse


GeneralizedNewtonianKind: TypeAlias = Literal[
    "power-law", "carreau-yasuda", "bingham", "herschel-bulkley"
]
YieldStressRegularization: TypeAlias = Literal["papanastasiou", "bercovier-engelman"]
ViscoelasticKind: TypeAlias = Literal[
    "oldroyd-b",
    "giesekus",
    "fene-p",
    "fene-cr",
    "linear-ptt",
    "exponential-ptt",
    "rolie-poly",
]


@jax.custom_jvp
def _exponential_quotient(value: Array) -> Array:
    """(1-exp(-x))/x, with its exact removable value and derivative at zero."""
    small = jnp.abs(value) <= jnp.sqrt(jnp.finfo(value.dtype).eps)
    operand = jnp.where(small, 1.0, value)
    series = 1.0 - value / 2 + value**2 / 6 - value**3 / 24
    return jnp.where(small, series, -jnp.expm1(-value) / operand)


@_exponential_quotient.defjvp
def _exponential_quotient_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (value,), (tangent,) = primals, tangents
    small = jnp.abs(value) <= jnp.sqrt(jnp.finfo(value.dtype).eps)
    operand = jnp.where(small, 1.0, value)
    derivative = (jnp.expm1(-value) + value * jnp.exp(-value)) / operand**2
    derivative = jnp.where(small, -0.5 + value / 3 - value**2 / 8, derivative)
    return _exponential_quotient(value), derivative * tangent


@final
class GeneralizedNewtonianEvaluation(StrictModule):
    """Apparent viscosity and pointwise domain evidence, including zero rate."""

    viscosity_pa_s: Array
    viscosity_defined: Array
    finite: Array
    successful: Array


@final
class GeneralizedNewtonianLaw(StrictModule):
    """Generalized Newtonian law; ``regularization_s=0`` means unsmoothed yield."""

    kind: GeneralizedNewtonianKind = eqx.field(static=True)
    zero_shear_viscosity_pa_s: float = eqx.field(static=True)
    infinite_shear_viscosity_pa_s: float = eqx.field(static=True)
    consistency_pa_s_n: float = eqx.field(static=True)
    power_index: float = eqx.field(static=True)
    time_constant_s: float = eqx.field(static=True)
    yasuda_exponent: float = eqx.field(static=True)
    yield_stress_pa: float = eqx.field(static=True)
    regularization_s: float = eqx.field(static=True)
    yield_regularization: YieldStressRegularization = eqx.field(static=True)
    rate_regularization: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: GeneralizedNewtonianKind,
        zero_shear_viscosity_pa_s: float,
        infinite_shear_viscosity_pa_s: float = 0.0,
        consistency_pa_s_n: float = 1.0,
        power_index: float = 1.0,
        time_constant_s: float = 1.0,
        yasuda_exponent: float = 2.0,
        yield_stress_pa: float = 0.0,
        regularization_s: float = 1.0e3,
        yield_regularization: YieldStressRegularization = "papanastasiou",
        rate_regularization: float = 0.0,
    ) -> None:
        kind_ = parse(kind, GeneralizedNewtonianKind, "kind")
        yield_regularization_ = parse(
            yield_regularization,
            YieldStressRegularization,
            "yield_regularization",
        )
        values = (
            zero_shear_viscosity_pa_s,
            infinite_shear_viscosity_pa_s,
            consistency_pa_s_n,
            power_index,
            time_constant_s,
            yasuda_exponent,
            yield_stress_pa,
            regularization_s,
            rate_regularization,
        )
        if (
            not all(isfinite(value) for value in values)
            or zero_shear_viscosity_pa_s < 0
            or infinite_shear_viscosity_pa_s < 0
            or consistency_pa_s_n <= 0
            or power_index <= 0
            or time_constant_s <= 0
            or yasuda_exponent <= 0
            or yield_stress_pa < 0
            or regularization_s < 0
            or rate_regularization < 0
        ):
            raise ValueError(
                "Generalized-Newtonian parameters are outside physical bounds."
            )
        self.kind = kind_
        self.zero_shear_viscosity_pa_s = zero_shear_viscosity_pa_s
        self.infinite_shear_viscosity_pa_s = infinite_shear_viscosity_pa_s
        self.consistency_pa_s_n = consistency_pa_s_n
        self.power_index = power_index
        self.time_constant_s = time_constant_s
        self.yasuda_exponent = yasuda_exponent
        self.yield_stress_pa = yield_stress_pa
        self.regularization_s = regularization_s
        self.yield_regularization = yield_regularization_
        self.rate_regularization = float(rate_regularization)
        self.law_id = canonical_fingerprint(
            {
                "kind": "generalized-newtonian-law",
                "law": kind_,
                "yield_regularization": yield_regularization_,
                "coefficients": values,
            }
        )

    def _plastic_viscosity(self, rate: Array, positive: Array, /) -> Array:
        if self.rate_regularization > 0.0:
            effective_rate = jnp.hypot(
                rate,
                jnp.asarray(self.rate_regularization, dtype=rate.dtype),
            )
            return jnp.asarray(
                self.consistency_pa_s_n, dtype=rate.dtype
            ) * effective_rate ** (self.power_index - 1.0)
        # Inactive quotients use a neutral operand, never a physical rate floor.
        operand = jnp.where(positive, rate, 1.0)
        plastic = self.consistency_pa_s_n * operand ** (self.power_index - 1.0)
        zero_plastic = (
            jnp.inf
            if self.power_index < 1
            else self.consistency_pa_s_n
            if self.power_index == 1
            else 0.0
        )
        return jnp.where(positive, plastic, zero_plastic)

    def _yield_viscosity(self, rate: Array, positive: Array, /) -> Array:
        if self.regularization_s > 0.0:
            match self.yield_regularization:
                case "papanastasiou":
                    return (
                        self.yield_stress_pa
                        * self.regularization_s
                        * _exponential_quotient(self.regularization_s * rate)
                    )
                case "bercovier-engelman":
                    eps = jnp.asarray(1.0 / self.regularization_s, dtype=rate.dtype)
                    return jnp.asarray(
                        self.yield_stress_pa, dtype=rate.dtype
                    ) / jnp.hypot(rate, eps)
                case _:
                    assert_never(self.yield_regularization)
        operand = jnp.where(positive, rate, 1.0)
        return jnp.where(
            positive,
            self.yield_stress_pa / operand,
            jnp.inf if self.yield_stress_pa > 0 else 0.0,
        )

    def _static_plastic_bound(self) -> float:
        if self.power_index == 1.0:
            return self.consistency_pa_s_n
        if self.power_index < 1.0:
            if self.rate_regularization > 0.0:
                return self.consistency_pa_s_n * (
                    self.rate_regularization ** (self.power_index - 1.0)
                )
            return inf
        return inf

    def _static_yield_bound(self) -> float:
        if self.yield_stress_pa == 0.0:
            return 0.0
        if self.regularization_s > 0.0:
            return self.yield_stress_pa * self.regularization_s
        return inf

    def _static_maximum_apparent_viscosity(self) -> float:
        match self.kind:
            case "power-law":
                return self._static_plastic_bound()
            case "carreau-yasuda":
                if self.power_index < 1.0:
                    return max(
                        self.zero_shear_viscosity_pa_s,
                        self.infinite_shear_viscosity_pa_s,
                    )
                if (
                    self.power_index > 1.0
                    and self.zero_shear_viscosity_pa_s
                    > self.infinite_shear_viscosity_pa_s
                ):
                    return inf
                return self.zero_shear_viscosity_pa_s
            case "bingham" | "herschel-bulkley":
                return self._static_plastic_bound() + self._static_yield_bound()
            case _:
                assert_never(self.kind)

    def _bounded_maximum_apparent_viscosity(self, max_rate: Array, /) -> Array:
        match self.kind:
            case "power-law":
                if self.power_index <= 1.0:
                    return jnp.full_like(max_rate, self._static_plastic_bound())
                return self._plastic_viscosity(max_rate, max_rate > 0.0)
            case "carreau-yasuda":
                at_zero = self.viscosity(jnp.zeros_like(max_rate)).viscosity_pa_s
                at_max = self.viscosity(max_rate).viscosity_pa_s
                return jnp.maximum(at_zero, at_max)
            case "bingham" | "herschel-bulkley":
                plastic_max = (
                    jnp.full_like(max_rate, self._static_plastic_bound())
                    if self.power_index <= 1.0
                    else self._plastic_viscosity(max_rate, max_rate > 0.0)
                )
                return plastic_max + jnp.asarray(
                    self._static_yield_bound(), dtype=max_rate.dtype
                )
            case _:
                assert_never(self.kind)

    def maximum_apparent_viscosity(
        self, max_shear_rate_s_inv: ArrayLike | None = None, /
    ) -> Array:
        """Return a static/traced upper bound on apparent viscosity for CFL/preconditioning."""
        if max_shear_rate_s_inv is None:
            return jnp.asarray(self._static_maximum_apparent_viscosity())

        max_rate = jnp.asarray(max_shear_rate_s_inv)
        if not jnp.issubdtype(max_rate.dtype, jnp.inexact):
            max_rate = max_rate.astype(jnp.float32)
        max_rate = eqx.error_if(
            max_rate,
            jnp.any(~jnp.isfinite(max_rate) | (max_rate < 0.0)),
            "Maximum shear rate must be finite and non-negative.",
        )
        return self._bounded_maximum_apparent_viscosity(max_rate)

    def viscosity(self, shear_rate_s_inv: ArrayLike, /) -> GeneralizedNewtonianEvaluation:
        rate = jnp.asarray(shear_rate_s_inv)
        if not jnp.issubdtype(rate.dtype, jnp.inexact):
            rate = rate.astype(jnp.float32)
        valid = jnp.isfinite(rate) & (rate >= 0)
        positive = rate > 0
        plastic = self._plastic_viscosity(rate, positive)
        match self.kind:
            case "power-law":
                value = plastic
            case "carreau-yasuda":
                value = self.infinite_shear_viscosity_pa_s + (
                    self.zero_shear_viscosity_pa_s - self.infinite_shear_viscosity_pa_s
                ) * (1.0 + (self.time_constant_s * rate) ** self.yasuda_exponent) ** (
                    (self.power_index - 1.0) / self.yasuda_exponent
                )
            case "bingham" | "herschel-bulkley":
                value = plastic + self._yield_viscosity(rate, positive)
            case _:
                assert_never(self.kind)
        defined = valid & jnp.isfinite(value)
        return GeneralizedNewtonianEvaluation(
            value, defined, jnp.isfinite(value), defined
        )


@dataclass(frozen=True, slots=True)
class ViscoelasticLaw:
    kind: ViscoelasticKind
    polymer_viscosity_pa_s: float
    relaxation_time_s: float
    finite_extensibility: float = 100.0
    mobility_factor: float = 0.0
    ptt_epsilon: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", parse(self.kind, ViscoelasticKind, "kind"))
        if (
            not isfinite(self.polymer_viscosity_pa_s)
            or self.polymer_viscosity_pa_s <= 0
            or not isfinite(self.relaxation_time_s)
            or self.relaxation_time_s <= 0
            or not isfinite(self.finite_extensibility)
            or self.finite_extensibility <= 0
            or not isfinite(self.mobility_factor)
            or not 0 <= self.mobility_factor <= 1
            or not isfinite(self.ptt_epsilon)
            or self.ptt_epsilon < 0
        ):
            raise ValueError("Viscoelastic-law parameters are outside physical bounds.")

    def _validated_conformation(self, conformation: ArrayLike, /) -> Array:
        value = jnp.asarray(conformation)
        if value.ndim < 2 or value.shape[-1] == 0 or value.shape[-2] != value.shape[-1]:
            raise ValueError("Conformation must contain nonempty square tensors.")
        symmetric = 0.5 * (value + jnp.swapaxes(value, -1, -2))
        eigenvalues = jnp.linalg.eigvalsh(symmetric)
        invalid = jnp.any(~jnp.isfinite(symmetric)) | jnp.any(eigenvalues <= 0)
        if self.kind in ("fene-p", "fene-cr"):
            invalid = (
                invalid
                | (self.finite_extensibility <= value.shape[-1])
                | jnp.any(
                    jnp.trace(symmetric, axis1=-2, axis2=-1) >= self.finite_extensibility
                )
            )
        return eqx.error_if(
            symmetric,
            invalid,
            "Conformation must be finite, symmetric positive definite, and within extensibility.",
        )

    def stress(self, conformation: ArrayLike, /) -> Array:
        conformation_ = self._validated_conformation(conformation)
        dimension = conformation_.shape[-1]
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=conformation_.dtype), conformation_.shape
        )
        if self.kind in ("fene-p", "fene-cr"):
            trace = jnp.trace(conformation_, axis1=-2, axis2=-1)
            factor = (self.finite_extensibility - dimension) / (
                self.finite_extensibility - trace
            )
            return (
                self.polymer_viscosity_pa_s
                / self.relaxation_time_s
                * (factor[..., None, None] * conformation_ - identity)
            )
        return (
            self.polymer_viscosity_pa_s
            / self.relaxation_time_s
            * (conformation_ - identity)
        )

    def relaxation(self, conformation: ArrayLike, /) -> Array:
        conformation_ = self._validated_conformation(conformation)
        dimension = conformation_.shape[-1]
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=conformation_.dtype), conformation_.shape
        )
        delta = conformation_ - identity
        if self.kind == "giesekus":
            return (
                -(delta + self.mobility_factor * (delta @ delta)) / self.relaxation_time_s
            )
        if self.kind in ("fene-p", "fene-cr"):
            trace = jnp.trace(conformation_, axis1=-2, axis2=-1)
            factor = (self.finite_extensibility - dimension) / (
                self.finite_extensibility - trace
            )
            return (
                -(factor[..., None, None] * conformation_ - identity)
                / self.relaxation_time_s
            )
        if self.kind in ("linear-ptt", "exponential-ptt"):
            trace_delta = jnp.trace(delta, axis1=-2, axis2=-1)
            factor = 1.0 + self.ptt_epsilon * trace_delta
            if self.kind == "exponential-ptt":
                factor = jnp.exp(self.ptt_epsilon * trace_delta)
            return -factor[..., None, None] * delta / self.relaxation_time_s
        return -delta / self.relaxation_time_s

    def upper_convected_rate(
        self, conformation: ArrayLike, velocity_gradient: ArrayLike, /
    ) -> Array:
        conformation_ = self._validated_conformation(conformation)
        gradient = jnp.asarray(velocity_gradient)
        if gradient.shape != conformation_.shape:
            raise ValueError("Velocity gradient must match conformation tensors.")
        gradient = eqx.error_if(
            gradient,
            jnp.any(~jnp.isfinite(gradient)),
            "Velocity gradient must be finite.",
        )
        return (
            gradient @ conformation_
            + conformation_ @ jnp.swapaxes(gradient, -1, -2)
            + self.relaxation(conformation_)
        )

    def free_energy_density(self, conformation: ArrayLike, /) -> Array:
        value = self._validated_conformation(conformation)
        dimension = value.shape[-1]
        return (
            0.5
            * self.polymer_viscosity_pa_s
            / self.relaxation_time_s
            * (
                jnp.trace(value, axis1=-2, axis2=-1)
                - jnp.linalg.slogdet(value)[1]
                - dimension
            )
        )


@dataclass(frozen=True, slots=True)
class ThixotropicLaw:
    build_rate_s_inv: float
    breakdown_coefficient: float
    exponent: float = 1.0

    def __post_init__(self) -> None:
        if (
            not isfinite(self.build_rate_s_inv)
            or self.build_rate_s_inv < 0
            or not isfinite(self.breakdown_coefficient)
            or self.breakdown_coefficient < 0
            or not isfinite(self.exponent)
            or self.exponent <= 0
        ):
            raise ValueError("Thixotropic parameters are outside physical bounds.")

    def rate(self, structure: ArrayLike, shear_rate_s_inv: ArrayLike, /) -> Array:
        value = jnp.asarray(structure)
        rate = jnp.asarray(shear_rate_s_inv)
        if value.shape != rate.shape and value.shape != () and rate.shape != ():
            raise ValueError("Thixotropic structure and shear rate must align.")
        value = eqx.error_if(
            value,
            jnp.any(
                ~jnp.isfinite(value)
                | ~jnp.isfinite(rate)
                | (value < 0)
                | (value > 1)
                | (rate < 0)
            ),
            "Thixotropic structure/rate must be finite and physical.",
        )
        return (
            self.build_rate_s_inv * (1.0 - value)
            - self.breakdown_coefficient * rate**self.exponent * value
        )


def log_conformation(conformation: ArrayLike, /) -> Array:
    value = jnp.asarray(conformation)
    if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
        raise ValueError("Log conformation requires square tensors.")
    eigenvalues, eigenvectors = jnp.linalg.eigh(
        0.5 * (value + jnp.swapaxes(value, -1, -2))
    )
    eigenvalues = eqx.error_if(
        eigenvalues,
        jnp.any(~jnp.isfinite(eigenvalues) | (eigenvalues <= 0)),
        "Log conformation requires finite positive-definite tensors.",
    )
    return (eigenvectors * jnp.log(eigenvalues)[..., None, :]) @ jnp.swapaxes(
        eigenvectors, -1, -2
    )


def exp_conformation(logarithm: ArrayLike, /) -> Array:
    value = jnp.asarray(logarithm)
    if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
        raise ValueError("Exponential conformation requires square tensors.")
    value = eqx.error_if(
        value,
        jnp.any(~jnp.isfinite(value)),
        "Logarithmic conformation must be finite.",
    )
    eigenvalues, eigenvectors = jnp.linalg.eigh(value)
    return (eigenvectors * jnp.exp(eigenvalues)[..., None, :]) @ jnp.swapaxes(
        eigenvectors, -1, -2
    )


def rheology_candidate_profiles() -> tuple[CapabilityProfile, ...]:
    specs = (
        (
            "rheology.generalized-newtonian",
            {"laws": "power-carreau-bingham-herschel-bulkley"},
        ),
        ("rheology.viscoelastic", {"laws": "oldroyd-giesekus-fene-ptt-rolie-poly"}),
        ("rheology.thixotropic", {"state": "scalar-structure"}),
        ("rheology.log-conformation", {"stabilization": "spectral-log-exp"}),
    )
    return tuple(
        CapabilityProfile(
            f"{name}.profile",
            "phydrax",
            "candidate",
            (SupportTuple(name, attrs),),
            required_gates=("analytic-rheometry", "energy-dissipation", "jit-derivative"),
        )
        for name, attrs in specs
    )


__all__ = [
    "GeneralizedNewtonianEvaluation",
    "GeneralizedNewtonianKind",
    "GeneralizedNewtonianLaw",
    "ThixotropicLaw",
    "ViscoelasticKind",
    "ViscoelasticLaw",
    "YieldStressRegularization",
    "exp_conformation",
    "log_conformation",
    "rheology_candidate_profiles",
]
