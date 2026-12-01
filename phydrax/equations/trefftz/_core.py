#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._differentiation import AbstractConstructionCertificate, DerivativeRegularity
from ..._doc import DOC_KEY0
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._model import AbstractArrayModel, TRIAL_SPACE_CERTIFICATE_KEY
from ..._model._array import native_parameter_precision, value_derivative_contract
from ..._model._component import ModelExecutionContract, RandomnessContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse, PRNGKey


TrialEquationFamily: TypeAlias = Literal[
    "laplace",
    "polyharmonic",
    "helmholtz",
    "modified-helmholtz",
    "shifted-laplace",
    "constant-coefficient-ode-1d",
    "adjoint-heat",
    "adjoint-dispersion-1d",
    "linear-elasticity",
    "stokes",
    "dirac",
]
type TrialEquationParameterValue = int | float | tuple[float, ...]
TrialExactness: TypeAlias = Literal["algebraic"]
TrialCoverage: TypeAlias = Literal["finite-subspace", "finite-parametric-family"]
TrialValidityRegion: TypeAlias = Literal["all-space", "off-singular-support"]

TRIAL_SPACE_REPRESENTATION_KEY = "trial_space_runtime_representation"


class SimilarityNormalization(StrictModule, NonTrainableState):
    """Fixed translation and scalar dilation preserving Euclidean PDE structure."""

    center: Array
    scale: Array
    normalization_id: str = eqx.field(static=True)

    def __init__(self, center: ArrayLike, scale: float = 1.0, /) -> None:
        center_host = np.asarray(center, dtype=np.float64)
        scale_ = float(scale)
        if center_host.ndim != 1 or center_host.size < 2:
            raise ValueError(
                "SimilarityNormalization center must be a vector of size at least two."
            )
        if not np.all(np.isfinite(center_host)):
            raise ValueError("SimilarityNormalization center must be finite.")
        if not math.isfinite(scale_) or scale_ <= 0.0:
            raise ValueError("SimilarityNormalization scale must be finite and positive.")
        self.center = jnp.asarray(center_host, dtype=jnp.float64)
        self.scale = jnp.asarray(scale_, dtype=jnp.float64).reshape(())
        self.normalization_id = canonical_fingerprint(
            {
                "kind": "euclidean-similarity-normalization",
                "center": center_host.tolist(),
                "scale": scale_,
            }
        )

    @property
    def dimension(self) -> int:
        return self.center.shape[0]

    def __call__(self, point: ArrayLike, /) -> Array:
        value = jnp.asarray(point)
        if value.shape != (self.dimension,):
            raise ValueError(
                f"SimilarityNormalization expected shape ({self.dimension},); got {value.shape}."
            )
        return (value - self.center.astype(value.dtype)) / self.scale.astype(value.dtype)


class TrefftzResourceBudget(StrictModule, NonTrainableState):
    """Hard pre-allocation limits for one exact trial-space basis."""

    maximum_rank: int = eqx.field(static=True)
    maximum_monomials: int = eqx.field(static=True)
    maximum_basis_entries: int = eqx.field(static=True)
    maximum_basis_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_rank: int = 20_000,
        maximum_monomials: int = 100_000,
        maximum_basis_entries: int = 10_000_000,
        maximum_basis_bytes: int = 256 * 1024**2,
    ) -> None:
        values = tuple(
            (
                maximum_rank,
                maximum_monomials,
                maximum_basis_entries,
                maximum_basis_bytes,
            )
        )
        if any(value <= 0 for value in values):
            raise ValueError("Trefftz resource limits must be positive.")
        (
            self.maximum_rank,
            self.maximum_monomials,
            self.maximum_basis_entries,
            self.maximum_basis_bytes,
        ) = values

    def check(
        self,
        *,
        rank: int,
        monomials: int,
        basis_entries: int,
        basis_bytes: int,
    ) -> "TrefftzResourceEvidence":
        requested = {
            "rank": int(rank),
            "monomials": int(monomials),
            "basis_entries": int(basis_entries),
            "basis_bytes": int(basis_bytes),
        }
        limits = {
            "rank": self.maximum_rank,
            "monomials": self.maximum_monomials,
            "basis_entries": self.maximum_basis_entries,
            "basis_bytes": self.maximum_basis_bytes,
        }
        exceeded = tuple(name for name in requested if requested[name] > limits[name])
        if exceeded:
            details = ", ".join(
                f"{name}={requested[name]} > {limits[name]}" for name in exceeded
            )
            raise ValueError(f"Trefftz basis exceeds its resource budget: {details}.")
        return TrefftzResourceEvidence(
            rank=requested["rank"],
            monomials=requested["monomials"],
            basis_entries=requested["basis_entries"],
            basis_bytes=requested["basis_bytes"],
        )


class TrefftzResourceEvidence(StrictModule, NonTrainableState):
    """Realized storage dimensions admitted by a resource budget."""

    rank: int = eqx.field(static=True)
    monomials: int = eqx.field(static=True)
    basis_entries: int = eqx.field(static=True)
    basis_bytes: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self, *, rank: int, monomials: int, basis_entries: int, basis_bytes: int
    ) -> None:
        self.rank = int(rank)
        self.monomials = int(monomials)
        self.basis_entries = int(basis_entries)
        self.basis_bytes = int(basis_bytes)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "trefftz-resource-evidence",
                "rank": self.rank,
                "monomials": self.monomials,
                "basis_entries": self.basis_entries,
                "basis_bytes": self.basis_bytes,
            }
        )


def _normalize_equation_parameters(
    equation_parameters: Mapping[str, TrialEquationParameterValue]
    | Sequence[tuple[str, TrialEquationParameterValue]],
    /,
) -> tuple[tuple[str, TrialEquationParameterValue], ...]:
    items = sorted(dict(equation_parameters).items(), key=lambda item: item[0])
    normalized: list[tuple[str, TrialEquationParameterValue]] = []
    for name, value in items:
        if not name:
            raise ValueError("Trefftz equation-parameter names must be nonempty.")
        if isinstance(value, tuple):
            normalized.append((name, tuple(float(entry) for entry in value)))
        else:
            normalized.append((name, value))
    return tuple(normalized)


def _validate_certificate_domain(
    equation_family: TrialEquationFamily,
    ambient_dimension: int,
    field_shape: Sequence[int],
    coverage: TrialCoverage,
    linear_in_coefficients: bool,
    validity_region: TrialValidityRegion,
    singular_support_id: str | None,
    /,
) -> tuple[int, tuple[int, ...], TrialCoverage, TrialValidityRegion, str | None]:
    dimension = int(ambient_dimension)
    shape = tuple(field_shape)
    coverage_ = parse(coverage, TrialCoverage, "coverage")
    if coverage_ == "finite-subspace" and not linear_in_coefficients:
        raise ValueError(
            "A finite-subspace certificate must be linear in its coefficients."
        )
    validity = parse(validity_region, TrialValidityRegion, "validity_region")
    singular_support = None if singular_support_id is None else str(singular_support_id)
    if validity == "all-space" and singular_support is not None:
        raise ValueError("All-space trial fields cannot declare singular support.")
    if validity == "off-singular-support" and not singular_support:
        raise ValueError(
            "Off-singular-support trial fields require a singular support ID."
        )
    if equation_family == "constant-coefficient-ode-1d":
        if dimension != 1:
            raise ValueError(
                "constant-coefficient-ode-1d Trefftz certificates require ambient_dimension == 1."
            )
    elif dimension < 2:
        raise ValueError("Trefftz certificates require ambient_dimension >= 2.")
    if any(value <= 0 for value in shape):
        raise ValueError("Trial-space field dimensions must be positive.")
    return dimension, shape, coverage_, validity, singular_support


def _validate_certificate_residual(
    construction_residual: ArrayLike,
    construction_tolerance: float,
    /,
) -> tuple[Array, float]:
    tolerance = float(construction_tolerance)
    residual = jnp.asarray(construction_residual, dtype=jnp.float64).reshape(())
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Trefftz construction tolerance must be finite and nonnegative.")
    residual_host = float(residual)
    if not math.isfinite(residual_host) or residual_host < 0.0:
        raise ValueError("Trefftz construction residual must be finite and nonnegative.")
    if residual_host > tolerance:
        raise ValueError(
            f"Trefftz construction residual exceeds tolerance: {residual_host:.3e} > {tolerance:.3e}."
        )
    return residual, tolerance


class TrialSpaceCertificate(AbstractConstructionCertificate):
    """Construction claim for a finite PDE-satisfying trial space."""

    capability_id: ClassVar[str] = "exact-pde-trial-space"
    equation_family: TrialEquationFamily = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    field_shape: tuple[int, ...] = eqx.field(static=True)
    construction: str = eqx.field(static=True)
    equation_parameters: tuple[tuple[str, TrialEquationParameterValue], ...] = eqx.field(
        static=True
    )
    exactness: TrialExactness = eqx.field(static=True)
    coverage: TrialCoverage = eqx.field(static=True)
    linear_in_coefficients: bool = eqx.field(static=True)
    homogeneous_equation: bool = eqx.field(static=True)
    validity_region: TrialValidityRegion = eqx.field(static=True)
    singular_support_id: str | None = eqx.field(static=True)
    normalization_id: str = eqx.field(static=True)
    basis_id: str = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    representation_id: str | None = eqx.field(static=True)
    assumptions: tuple[str, ...] = eqx.field(static=True)
    construction_residual: Array
    construction_tolerance: float = eqx.field(static=True)
    certificate_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        equation_family: TrialEquationFamily,
        ambient_dimension: int,
        field_shape: Sequence[int] = (),
        construction: str,
        equation_parameters: Mapping[str, TrialEquationParameterValue]
        | Sequence[tuple[str, TrialEquationParameterValue]] = (),
        normalization_id: str,
        basis_id: str,
        rank: int,
        assumptions: Sequence[str],
        construction_residual: ArrayLike,
        construction_tolerance: float,
        representation_id: str | None = None,
        coverage: TrialCoverage = "finite-subspace",
        linear_in_coefficients: bool = True,
        validity_region: TrialValidityRegion = "all-space",
        singular_support_id: str | None = None,
    ) -> None:
        equation_family = parse(equation_family, TrialEquationFamily, "equation_family")
        dimension, shape, coverage_, validity, singular_support = (
            _validate_certificate_domain(
                equation_family,
                ambient_dimension,
                field_shape,
                coverage,
                linear_in_coefficients,
                validity_region,
                singular_support_id,
            )
        )
        rank_ = int(rank)
        if rank_ <= 0:
            raise ValueError("Trefftz certificates require positive rank.")
        if not construction or not normalization_id or not basis_id:
            raise ValueError(
                "Trefftz construction, normalization, and basis IDs are required."
            )
        parameters = _normalize_equation_parameters(equation_parameters)
        assumptions_ = tuple(str(value) for value in assumptions)
        if not assumptions_ or any(not value for value in assumptions_):
            raise ValueError("Trefftz certificates require nonempty assumptions.")
        residual, tolerance = _validate_certificate_residual(
            construction_residual, construction_tolerance
        )
        representation = None if representation_id is None else str(representation_id)
        if representation_id is not None and not representation:
            raise ValueError("Trefftz representation_id must be non-empty when supplied.")
        self.equation_family = equation_family
        self.ambient_dimension = dimension
        self.field_shape = shape
        self.construction = str(construction)
        self.equation_parameters = parameters
        self.exactness = "algebraic"
        self.coverage = coverage_
        self.linear_in_coefficients = bool(linear_in_coefficients)
        self.homogeneous_equation = True
        self.validity_region = validity
        self.singular_support_id = singular_support
        self.normalization_id = str(normalization_id)
        self.basis_id = str(basis_id)
        self.representation_id = representation
        self.rank = rank_
        self.assumptions = assumptions_
        self.construction_residual = residual
        self.construction_tolerance = tolerance
        self.certificate_id = canonical_fingerprint(
            {
                "kind": "trefftz-trial-space-certificate",
                "equation_family": equation_family,
                "ambient_dimension": dimension,
                "field_shape": list(shape),
                "construction": construction,
                "equation_parameters": [
                    [name, list(val) if isinstance(val, tuple) else val]
                    for name, val in parameters
                ],
                "normalization_id": normalization_id,
                "basis_id": basis_id,
                "representation_id": self.representation_id,
                "rank": rank_,
                "assumptions": list(assumptions_),
                "exactness": self.exactness,
                "coverage": self.coverage,
                "linear_in_coefficients": self.linear_in_coefficients,
                "validity_region": validity,
                "singular_support_id": singular_support,
            }
        )

    def for_field_shape(self, field_shape: Sequence[int], /) -> "TrialSpaceCertificate":
        return TrialSpaceCertificate(
            equation_family=self.equation_family,
            ambient_dimension=self.ambient_dimension,
            field_shape=field_shape,
            construction=self.construction,
            equation_parameters=self.equation_parameters,
            normalization_id=self.normalization_id,
            basis_id=self.basis_id,
            representation_id=self.representation_id,
            rank=self.rank,
            assumptions=self.assumptions,
            construction_residual=self.construction_residual,
            construction_tolerance=self.construction_tolerance,
            validity_region=self.validity_region,
            coverage=self.coverage,
            linear_in_coefficients=self.linear_in_coefficients,
            singular_support_id=self.singular_support_id,
        )


def _trial_space_regularity(
    certificate: TrialSpaceCertificate,
    /,
    *,
    degree_bound: int | None = None,
) -> DerivativeRegularity:
    # Solutions of the certified homogeneous elliptic equations are real-analytic
    # wherever the equation holds: everywhere, or off the singular source support.
    support = (
        None if certificate.validity_region == "all-space" else "off-source-singularities"
    )
    return DerivativeRegularity.smooth(degree_bound=degree_bound, support=support)


def trial_target_fingerprint(
    points: ArrayLike,
    ambient_dimension: int,
    /,
) -> str:
    values = jnp.asarray(points, dtype=jnp.float64)
    dimension = int(ambient_dimension)
    if dimension <= 0 or values.ndim < 1 or values.shape[-1] != dimension:
        raise ValueError("Trial target points must end in the ambient dimension.")
    flattened = values.reshape((-1, dimension))
    if flattened.shape[0] == 0:
        raise ValueError("Trial target points must be nonempty.")
    return canonical_fingerprint(
        {
            "kind": "trial-space-target-points",
            "points": array_tree_fingerprint(flattened),
        }
    )


class AbstractTrialSpaceAdmissibility(StrictModule, NonTrainableState):
    """Abstract target-domain evidence for a restricted-validity trial field."""

    pde_membership_valid: eqx.AbstractVar[Array]
    accuracy_supported: eqx.AbstractVar[Array]
    target_count: eqx.AbstractVar[int]
    target_fingerprint: eqx.AbstractVar[str]
    singular_support_id: eqx.AbstractVar[str]
    report_id: eqx.AbstractVar[str]


class TrialSpaceAuditReport(StrictModule, NonTrainableState):
    """Sampled residual evidence for one certified trial field."""

    finite: Array
    maximum_residual: Array
    root_mean_square_residual: Array
    reference_scale: Array
    tolerance: Array
    valid: Array
    pde_membership_valid: Array
    evaluation_accuracy_supported: Array
    admissibility_report_id: str | None = eqx.field(static=True)
    point_count: int = eqx.field(static=True)
    certificate_id: str = eqx.field(static=True)
    audit_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        finite: ArrayLike,
        maximum_residual: ArrayLike,
        root_mean_square_residual: ArrayLike,
        reference_scale: ArrayLike,
        tolerance: ArrayLike,
        point_count: int,
        certificate_id: str,
        point_fingerprint: str,
        pde_membership_valid: ArrayLike = True,
        evaluation_accuracy_supported: ArrayLike = True,
        admissibility_report_id: str | None = None,
    ) -> None:
        finite_ = jnp.asarray(finite, dtype=jnp.bool_).reshape(())
        maximum = jnp.asarray(maximum_residual, dtype=jnp.float64).reshape(())
        rms = jnp.asarray(root_mean_square_residual, dtype=jnp.float64).reshape(())
        scale = jnp.asarray(reference_scale, dtype=jnp.float64).reshape(())
        tolerance_ = jnp.asarray(tolerance, dtype=jnp.float64).reshape(())
        membership = jnp.asarray(pde_membership_valid, dtype=jnp.bool_).reshape(())
        accuracy = jnp.asarray(
            evaluation_accuracy_supported,
            dtype=jnp.bool_,
        ).reshape(())
        count = int(point_count)
        if count <= 0:
            raise ValueError("Trial-space audits require at least one point.")
        if not certificate_id or not point_fingerprint:
            raise ValueError(
                "Trial-space audits require certificate and point fingerprints."
            )
        self.finite = finite_
        self.maximum_residual = maximum
        self.root_mean_square_residual = rms
        self.reference_scale = scale
        self.tolerance = tolerance_
        self.pde_membership_valid = membership
        self.evaluation_accuracy_supported = accuracy
        self.admissibility_report_id = (
            None if admissibility_report_id is None else str(admissibility_report_id)
        )
        self.valid = finite_ & membership & accuracy & (maximum <= tolerance_)
        self.point_count = count
        self.certificate_id = str(certificate_id)
        self.audit_id = canonical_fingerprint(
            {
                "kind": "trefftz-trial-space-audit",
                "certificate_id": certificate_id,
                "point_fingerprint": point_fingerprint,
                "point_count": count,
                "admissibility_report_id": self.admissibility_report_id,
            }
        )


class AbstractTrefftzBasis(StrictModule, NonTrainableState):
    """Abstract fixed feature basis whose span satisfies one homogeneous PDE."""

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def rank(self) -> int:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def dtype(self) -> jnp.dtype:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def basis_id(self) -> str:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def certificate(self) -> TrialSpaceCertificate:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def resource_evidence(self) -> TrefftzResourceEvidence:
        raise NotImplementedError

    @abc.abstractmethod
    def evaluate(self, point: ArrayLike, /) -> Array:
        raise NotImplementedError

    def _value_regularity(self) -> DerivativeRegularity:
        return _trial_space_regularity(self.certificate)


class _AbstractTrialSpaceField(AbstractArrayModel):
    """Deterministic array model certified by one `TrialSpaceCertificate`."""

    @abc.abstractmethod
    def model_metadata(self) -> Mapping[str, Any]:
        raise NotImplementedError

    def model_execution_contract(self) -> ModelExecutionContract:
        return self._execution_contract(
            value_derivative_contract(self._value_regularity()),
            precision=native_parameter_precision(self),
            randomness=RandomnessContract("deterministic"),
        )

    def _value_regularity(self) -> DerivativeRegularity:
        return _trial_space_regularity(self.model_metadata()[TRIAL_SPACE_CERTIFICATE_KEY])


class LinearTrefftzField(_AbstractTrialSpaceField):
    """Trainable real linear combination of one fixed Trefftz basis."""

    basis: AbstractTrefftzBasis
    coefficients: Array
    in_size: int
    out_size: int | Literal["scalar"]

    def __init__(
        self,
        basis: AbstractTrefftzBasis,
        /,
        *,
        out_size: int | Literal["scalar"] = "scalar",
        initial_scale: float = 0.0,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        if not isinstance(basis, AbstractTrefftzBasis):
            raise TypeError("LinearTrefftzField requires an AbstractTrefftzBasis.")
        output_count = 1 if out_size == "scalar" else int(out_size)
        scale = float(initial_scale)
        if output_count <= 0:
            raise ValueError("LinearTrefftzField out_size must be positive.")
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(
                "LinearTrefftzField initial_scale must be finite and nonnegative."
            )
        shape = (output_count, basis.rank)
        if scale == 0.0:
            coefficients = jnp.zeros(shape, dtype=basis.dtype)
        else:
            coefficients = (
                scale
                * jr.normal(key, shape, dtype=basis.dtype)
                / math.sqrt(float(basis.rank))
            )
        self.basis = basis
        self.coefficients = coefficients
        self.in_size = basis.dimension
        self.out_size = out_size

    def __call__(self, point: Array, /, *, key: Any = None) -> Array:
        del key
        features = self.basis.evaluate(point)
        values = self.coefficients @ features
        if self.out_size == "scalar":
            return values.reshape(())
        return values

    def model_metadata(self) -> Mapping[str, Any]:
        field_shape = () if self.out_size == "scalar" else (int(self.out_size),)
        return {
            TRIAL_SPACE_CERTIFICATE_KEY: self.basis.certificate.for_field_shape(
                field_shape
            )
        }

    def _value_regularity(self) -> DerivativeRegularity:
        return self.basis._value_regularity()


__all__ = [
    "AbstractTrialSpaceAdmissibility",
    "AbstractTrefftzBasis",
    "LinearTrefftzField",
    "SimilarityNormalization",
    "TrefftzResourceBudget",
    "TrefftzResourceEvidence",
    "TRIAL_SPACE_REPRESENTATION_KEY",
    "TrialCoverage",
    "trial_target_fingerprint",
    "TrialEquationFamily",
    "TrialExactness",
    "TrialSpaceAuditReport",
    "TrialSpaceCertificate",
    "TrialValidityRegion",
]
