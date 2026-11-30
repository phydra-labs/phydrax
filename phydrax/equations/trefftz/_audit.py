#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import assert_never, Literal

import jax.numpy as jnp
import numpy as np

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._model import TRIAL_SPACE_CERTIFICATE_KEY
from ...domain import DomainFunction, GridBatch, PointBatch
from ...metrix.clifford import CliffordAlgebraSpec, CliffordBladeLayout
from ...operators.differential import clifford_dirac, laplacian, partial_n
from ._core import (
    AbstractTrialSpaceAdmissibility,
    TRIAL_SPACE_REPRESENTATION_KEY,
    trial_target_fingerprint,
    TrialEquationParameterValue,
    TrialSpaceAuditReport,
    TrialSpaceCertificate,
)


def _audit_target_points(
    batch: PointBatch | GridBatch,
    var: str,
    ambient_dimension: int,
    /,
) -> jnp.ndarray:
    payload = batch.points[var]
    if isinstance(payload, tuple):
        if len(payload) != ambient_dimension:
            raise ValueError(
                "Coordinate-separable audit inputs must match the ambient dimension."
            )
        coordinate_axes = tuple(jnp.asarray(field.data) for field in payload)
        meshes = jnp.meshgrid(*coordinate_axes, indexing="ij")
        return jnp.stack(meshes, axis=-1)
    values = jnp.asarray(payload.data)
    if values.ndim < 1 or values.shape[-1] != ambient_dimension:
        raise ValueError("Audit target points must end in the ambient dimension.")
    return values


def _validate_admissibility(
    certificate: TrialSpaceCertificate,
    batch: PointBatch | GridBatch,
    var: str,
    admissibility: AbstractTrialSpaceAdmissibility | None,
    /,
) -> tuple[jnp.ndarray, jnp.ndarray, str | None]:
    if certificate.validity_region == "all-space":
        if admissibility is not None:
            raise ValueError(
                "All-space trial certificates do not accept admissibility reports."
            )
        return jnp.asarray(True), jnp.asarray(True), None

    if not isinstance(admissibility, AbstractTrialSpaceAdmissibility):
        raise TypeError(
            "Off-singular-support trial audits require matching target admissibility evidence."
        )
    if admissibility.singular_support_id != certificate.singular_support_id:
        raise ValueError(
            "Target admissibility evidence does not match the certified singular support."
        )
    points = _audit_target_points(batch, var, certificate.ambient_dimension)
    fingerprint = trial_target_fingerprint(points, certificate.ambient_dimension)
    if admissibility.target_fingerprint != fingerprint:
        raise ValueError("Target admissibility evidence does not match the audit batch.")
    point_count = points.size // certificate.ambient_dimension
    if admissibility.target_count != point_count:
        raise ValueError(
            "Target admissibility evidence has the wrong number of audit points."
        )
    if not bool(np.asarray(admissibility.pde_membership_valid)):
        raise ValueError(
            "Trial-space audit targets intersect or lie on the certified singular support."
        )
    return (
        jnp.asarray(admissibility.pde_membership_valid, dtype=jnp.bool_),
        jnp.asarray(admissibility.accuracy_supported, dtype=jnp.bool_),
        admissibility.report_id,
    )


def trial_space_certificate(field: DomainFunction, /) -> TrialSpaceCertificate:
    """Return the exact trial-space certificate attached to a bound field."""

    if not isinstance(field, DomainFunction):
        raise TypeError("trial_space_certificate requires a DomainFunction.")
    value = field.metadata.get(TRIAL_SPACE_CERTIFICATE_KEY)
    if not isinstance(value, TrialSpaceCertificate):
        raise TypeError("DomainFunction has no TrialSpaceCertificate.")
    return value


def _require_scalar_param(
    parameters: Mapping[str, TrialEquationParameterValue],
    name: str,
    /,
) -> float:
    if name not in parameters:
        raise ValueError(f"TrialSpaceCertificate is missing required parameter {name!r}.")
    value = parameters[name]
    if isinstance(value, tuple):
        raise TypeError(f"TrialSpaceCertificate parameter {name!r} must be scalar.")
    return float(value)


def _require_int_param(
    parameters: Mapping[str, TrialEquationParameterValue],
    name: str,
    /,
) -> int:
    if name not in parameters:
        raise ValueError(f"TrialSpaceCertificate is missing required parameter {name!r}.")
    value = parameters[name]
    if isinstance(value, tuple):
        raise TypeError(f"TrialSpaceCertificate parameter {name!r} must be an integer.")
    return int(value)


def _require_coeffs_param(
    parameters: Mapping[str, TrialEquationParameterValue], /
) -> tuple[float, ...]:
    if "coefficients" not in parameters:
        raise ValueError(
            "TrialSpaceCertificate is missing required parameter 'coefficients'."
        )
    value = parameters["coefficients"]
    if not isinstance(value, tuple) or len(value) < 2:
        raise ValueError(
            "TrialSpaceCertificate parameter 'coefficients' must be a tuple of length >= 2."
        )
    return value


def _resolve_shift_param(
    parameters: Mapping[str, TrialEquationParameterValue],
    /,
    *,
    default_zero: bool = False,
) -> float | complex:
    if "shift_real" in parameters or "shift_imag" in parameters:
        real_part = (
            _require_scalar_param(parameters, "shift_real")
            if "shift_real" in parameters
            else 0.0
        )
        imag_part = (
            _require_scalar_param(parameters, "shift_imag")
            if "shift_imag" in parameters
            else 0.0
        )
        return real_part if imag_part == 0.0 else complex(real_part, imag_part)
    if "shift" in parameters:
        return _require_scalar_param(parameters, "shift")
    if default_zero:
        return 0.0
    raise ValueError(
        "TrialSpaceCertificate is missing required 'shift' or ('shift_real', 'shift_imag')."
    )


def _resolve_diffusivity_param(
    parameters: Mapping[str, TrialEquationParameterValue], /
) -> float:
    if "diffusivity" in parameters:
        return _require_scalar_param(parameters, "diffusivity")
    if "diffusion" in parameters:
        return _require_scalar_param(parameters, "diffusion")
    raise ValueError(
        "Adjoint-heat TrialSpaceCertificate requires 'diffusivity' or 'diffusion'."
    )


def _constant_coeff_1d_residual(
    field: DomainFunction,
    coeffs: tuple[float, ...],
    shift: float | complex,
    *,
    var: str,
    mode: Literal["reverse", "forward"],
    adjoint: bool,
) -> DomainFunction:
    accum: DomainFunction | None = None
    for j, coeff in enumerate(coeffs):
        if coeff == 0.0:
            continue
        signed = ((-1.0) ** j) * coeff if adjoint else coeff
        deriv = field if j == 0 else partial_n(field, var=var, axis=0, order=j, mode=mode)
        term = signed * deriv
        accum = term if accum is None else accum + term
    if accum is None:
        raise ValueError(
            "1D operator coefficients must contain at least one nonzero entry."
        )
    if shift != 0.0:
        accum = accum + shift * field
    return accum


def _adjoint_heat_residual(
    field: DomainFunction,
    ambient_dimension: int,
    diffusivity: float,
    *,
    var: str,
    mode: Literal["reverse", "forward"],
) -> DomainFunction:
    spatial_dim = ambient_dimension - 1
    dt_field = partial_n(field, var=var, axis=spatial_dim, order=1, mode=mode)
    spatial_lap: DomainFunction | None = None
    for axis in range(spatial_dim):
        d2_axis = partial_n(field, var=var, axis=axis, order=2, mode=mode)
        spatial_lap = d2_axis if spatial_lap is None else spatial_lap + d2_axis
    if spatial_lap is None:
        raise ValueError("Adjoint-heat certificate requires ambient_dimension >= 2.")
    return -dt_field - diffusivity * spatial_lap


def _dirac_residual(
    field: DomainFunction,
    certificate: TrialSpaceCertificate,
    *,
    var: str,
    mode: Literal["reverse", "forward"],
) -> DomainFunction:
    representation = field.metadata.get(TRIAL_SPACE_REPRESENTATION_KEY)
    if (
        not isinstance(representation, tuple)
        or len(representation) != 2
        or not isinstance(representation[0], CliffordAlgebraSpec)
        or not isinstance(representation[1], CliffordBladeLayout)
    ):
        raise TypeError(
            "Dirac trial audit requires bound Clifford algebra and layout metadata."
        )
    algebra, layout = representation
    if certificate.representation_id != algebra.algebra_id:
        raise ValueError(
            "Dirac trial certificate and runtime Clifford algebra do not match."
        )
    return clifford_dirac(field, algebra, layout, var=var, mode=mode)


def _build_pde_residual(
    field: DomainFunction,
    certificate: TrialSpaceCertificate,
    *,
    var: str,
    mode: Literal["reverse", "forward"],
) -> tuple[DomainFunction, int]:
    parameters = dict(certificate.equation_parameters)
    family = certificate.equation_family
    match family:
        case "laplace":
            return laplacian(field, var=var, mode=mode), 2
        case "polyharmonic":
            order = _require_int_param(parameters, "order")
            residual = field
            for _ in range(order):
                residual = laplacian(residual, var=var, mode=mode)
            return residual, 2 * order
        case "helmholtz":
            wavenumber = _require_scalar_param(parameters, "wavenumber")
            return laplacian(field, var=var, mode=mode) + (wavenumber**2) * field, 2
        case "modified-helmholtz":
            kappa = _require_scalar_param(parameters, "kappa")
            return -laplacian(field, var=var, mode=mode) + (kappa**2) * field, 2
        case "shifted-laplace":
            shift_val = _resolve_shift_param(parameters)
            return -laplacian(field, var=var, mode=mode) + shift_val * field, 2
        case "constant-coefficient-ode-1d":
            coeffs = _require_coeffs_param(parameters)
            shift_val = _resolve_shift_param(parameters, default_zero=True)
            residual = _constant_coeff_1d_residual(
                field, coeffs, shift_val, var=var, mode=mode, adjoint=False
            )
            return residual, len(coeffs) - 1
        case "adjoint-heat":
            diffusivity = _resolve_diffusivity_param(parameters)
            residual = _adjoint_heat_residual(
                field, certificate.ambient_dimension, diffusivity, var=var, mode=mode
            )
            return residual, 2
        case "adjoint-dispersion-1d":
            coeffs = _require_coeffs_param(parameters)
            shift_val = _resolve_shift_param(parameters, default_zero=True)
            dt_field = partial_n(field, var=var, axis=1, order=1, mode=mode)
            lstar_field = _constant_coeff_1d_residual(
                field, coeffs, shift_val, var=var, mode=mode, adjoint=True
            )
            return -dt_field + lstar_field, max(1, len(coeffs) - 1)
        case "dirac":
            return _dirac_residual(field, certificate, var=var, mode=mode), 1
        case "linear-elasticity" | "stokes":
            raise ValueError(f"Unsupported trial-space family {family!r}.")
        case _:
            assert_never(family)


def audit_trial_space(
    field: DomainFunction,
    batch: PointBatch | GridBatch,
    /,
    *,
    var: str = "x",
    mode: Literal["reverse", "forward"] = "forward",
    tolerance: float | None = None,
    admissibility: AbstractTrialSpaceAdmissibility | None = None,
) -> TrialSpaceAuditReport:
    """Audit one certified PDE residual after validating its target domain."""

    certificate = trial_space_certificate(field)
    if not isinstance(batch, (PointBatch, GridBatch)):
        raise TypeError("audit_trial_space requires a PointBatch or GridBatch.")
    if var not in field.deps:
        raise ValueError(f"Audit variable {var!r} is not a field dependency.")
    (
        pde_membership_valid,
        evaluation_accuracy_supported,
        admissibility_report_id,
    ) = _validate_admissibility(certificate, batch, var, admissibility)

    residual, differential_order = _build_pde_residual(
        field, certificate, var=var, mode=mode
    )

    residual_values = jnp.asarray(residual(batch).data)
    field_values = jnp.asarray(field(batch).data)
    absolute = jnp.abs(residual_values)
    finite = jnp.all(jnp.isfinite(residual_values)) & jnp.all(jnp.isfinite(field_values))
    maximum = jnp.max(absolute)
    rms = jnp.sqrt(jnp.mean(absolute * absolute))
    scale = jnp.maximum(jnp.max(jnp.abs(field_values)), 1.0)
    if tolerance is None:
        epsilon = np.finfo(np.dtype(jnp.real(field_values).dtype)).eps
        tolerance_value = (
            2048.0
            * epsilon
            * max(certificate.ambient_dimension, differential_order, 1)
            * scale
        )
    else:
        tolerance_ = float(tolerance)
        if not math.isfinite(tolerance_) or tolerance_ < 0.0:
            raise ValueError("Audit tolerance must be finite and nonnegative.")
        tolerance_value = jnp.asarray(tolerance_, dtype=jnp.real(field_values).dtype)

    output_count = math.prod(certificate.field_shape) if certificate.field_shape else 1
    point_count = field_values.size // int(output_count)
    point_fingerprint = canonical_fingerprint(
        {
            "kind": "trefftz-audit-points",
            "batch": array_tree_fingerprint(batch),
        }
    )
    return TrialSpaceAuditReport(
        finite=finite,
        maximum_residual=maximum,
        root_mean_square_residual=rms,
        reference_scale=scale,
        tolerance=tolerance_value,
        point_count=point_count,
        certificate_id=certificate.certificate_id,
        point_fingerprint=point_fingerprint,
        pde_membership_valid=pde_membership_valid,
        evaluation_accuracy_supported=evaluation_accuracy_supported,
        admissibility_report_id=admissibility_report_id,
    )


__all__ = ["audit_trial_space", "trial_space_certificate"]
