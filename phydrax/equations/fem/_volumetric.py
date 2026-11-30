#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import math
from collections.abc import Mapping
from numbers import Real
from typing import assert_never, final, Literal, TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...operators.mechanics import (
    decoupled_neo_hookean_first_piola_from_moduli,
    finite_strain_kinematics,
    neo_hookean_first_piola_from_moduli,
    NeoHookeanFormulation,
    NeoHookeanParameters,
)
from ...typing import parse
from .._variational import _CoefficientInput, coefficient, VariationalCoefficient


if TYPE_CHECKING:
    from ...variational import FunctionalContext, LocalFieldJet, LocalGeometry
    from .._finite_element_variational import FiniteElementExecutionContext


class _SupportBoundLocalDensity(StrictModule, NonTrainableState):
    """Internal contract for local functional densities carrying support-bound data."""

    __strict_abstract__ = True

    @abc.abstractmethod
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
        """Evaluate pointwise density with observed discretization support identities."""


type FiniteElementVolumetricStabilizationKind = Literal["none", "b_bar", "f_bar"]
type NeoHookeanSecondModulusKind = Literal["lame_lambda", "bulk_modulus"]


def _as_real_float_array(value: ArrayLike, name: str, /) -> Array:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real floating-point array.")
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array) or not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(f"{name} must be a real floating-point array.")
    return array


def _positive_cell_volumes(weights: Array, owner: str, /) -> Array:
    cell_volume = jnp.sum(weights, axis=-1)
    return eqx.error_if(
        cell_volume,
        jnp.any(~jnp.isfinite(cell_volume) | (cell_volume <= 0.0)),
        f"{owner} requires strictly positive finite cell volumes.",
    )


def _broadcast_cell_quadrature_scalar(
    value: ArrayLike,
    cells: int,
    quadrature: int,
    dtype: jnp.dtype,
    name: str,
    /,
) -> Array:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar or cell/quadrature array.")
    if isinstance(value, Real):
        array = jnp.asarray(value, dtype=dtype)
    else:
        array = jnp.asarray(value)
        if jnp.iscomplexobj(array) or not (
            jnp.issubdtype(array.dtype, jnp.floating)
            or jnp.issubdtype(array.dtype, jnp.integer)
        ):
            raise TypeError(f"{name} must be a real scalar or cell/quadrature array.")
        if jnp.issubdtype(array.dtype, jnp.integer):
            array = array.astype(dtype)
    if array.ndim == 0:
        return jnp.broadcast_to(array, (cells, quadrature))
    if array.shape == (cells,):
        return jnp.broadcast_to(array[:, None], (cells, quadrature))
    if array.shape == (cells, quadrature):
        return array
    raise ValueError(
        f"{name} must have shape (), ({cells},), or ({cells}, {quadrature}); "
        f"got {array.shape}."
    )


def _coerce_spatial_modulus(
    value: _CoefficientInput,
    coefficient_id: str | None,
    name: str,
    /,
) -> VariationalCoefficient:
    if isinstance(value, VariationalCoefficient):
        if coefficient_id is not None:
            raise ValueError(
                f"{name} coefficient_id cannot be supplied when {name} is already a "
                "VariationalCoefficient."
            )
        coeff = value
    else:
        coeff = coefficient(value, coefficient_id=coefficient_id)
    if coeff.location not in ("point", "cell", "quadrature"):
        raise ValueError(
            f"{name} location must be 'point', 'cell', or 'quadrature'; "
            f"got {coeff.location!r}."
        )
    if coeff.evaluator is None:
        if jnp.iscomplexobj(coeff.value):
            raise TypeError(f"{name} values must be real.")
        expected_ndim = {"point": 0, "cell": 1, "quadrature": 2}[coeff.location]
        if coeff.value.ndim != expected_ndim:
            raise ValueError(
                f"{name} with location {coeff.location!r} must have scalar field "
                f"rank {expected_ndim}; got shape {coeff.value.shape}."
            )
    return coeff


def _evaluate_spatial_modulus(
    coeff: VariationalCoefficient,
    points: Array,
    args: object,
    /,
    *,
    entity_indices: Array | None,
    support_id: str | None,
    entity_set_id: str | None,
    rule_id: str | None,
    name: str,
) -> Array:
    values = coeff.evaluate(
        points,
        args,
        entity_indices=entity_indices,
        support_id=support_id,
        entity_set_id=entity_set_id,
        rule_id=rule_id,
    )
    if jnp.iscomplexobj(values):
        raise TypeError(f"{name} evaluated values must be real.")
    point_shape = points.shape[:-1]
    if values.shape == ():
        return jnp.broadcast_to(values, point_shape)
    if values.shape != point_shape:
        raise ValueError(
            f"{name} must evaluate to shape {point_shape} or (); got {values.shape}."
        )
    return values


@final
class FiniteElementVolumetricStabilizationPlan(StrictModule, NonTrainableState):
    """Cell-averaged B-bar (small strain) or F-bar (finite strain) stabilization.

    B-bar follows Hughes (1980), IJNME 15:1413--1418, projecting only the
    volumetric dilatation onto a cell-constant average while preserving the
    local deviatoric strain. F-bar follows de Souza Neto et al. (1996),
    IJSS 33:3277--3296, rescaling admissible deformation gradients to match a
    blended cell-volume-averaged Jacobian without repairing inverted elements.
    """

    kind: FiniteElementVolumetricStabilizationKind = eqx.field(static=True)
    f_bar_blend: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: FiniteElementVolumetricStabilizationKind = "none",
        /,
        *,
        f_bar_blend: float = 1.0,
    ) -> None:
        kind_ = parse(kind, FiniteElementVolumetricStabilizationKind, "kind")
        if isinstance(f_bar_blend, bool) or not isinstance(f_bar_blend, Real):
            raise TypeError("f_bar_blend must be a real number in [0, 1].")
        blend = float(f_bar_blend)
        if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
            raise ValueError("f_bar_blend must lie in [0, 1].")
        self.kind = kind_
        self.f_bar_blend = blend
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-volumetric-stabilization",
                "mode": kind_,
                "f_bar_blend": blend,
            }
        )


def cell_averaged_basis_gradients(
    physical_gradients: ArrayLike,
    physical_weights: ArrayLike,
    /,
) -> Array:
    r"""Compute volume-averaged basis gradients ``(sum_q w_q grad N) / sum_q w_q``.

    ``physical_gradients`` has shape ``(cells, quadrature, width, dimension)``
    and ``physical_weights`` has shape ``(cells, quadrature)``. Returns shape
    ``(cells, width, dimension)``.
    """
    gradients = _as_real_float_array(physical_gradients, "physical_gradients")
    weights = _as_real_float_array(physical_weights, "physical_weights")
    if gradients.ndim != 4 or gradients.shape[1] < 1 or gradients.shape[3] < 1:
        raise ValueError(
            "physical_gradients must have shape (cells, quadrature, width, dimension) "
            "with positive quadrature and dimension."
        )
    if weights.ndim != 2 or weights.shape != gradients.shape[:2]:
        raise ValueError(
            "physical_weights must have shape (cells, quadrature) matching "
            "physical_gradients."
        )
    cell_volume = _positive_cell_volumes(weights, "B-bar cell averaging")
    weighted_sum = ein.contract("cq,cqid->cid", weights, gradients)
    return weighted_sum / cell_volume[:, None, None]


def b_bar_strain_gradient(
    u_grad: ArrayLike,
    physical_weights: ArrayLike,
    /,
) -> Array:
    r"""Replace the local volumetric trace of ``u_grad`` with its cell average.

    Accepts square trailing displacement gradients of shape
    ``(cells, quadrature, d, d)`` in either ``(coord, comp)`` or
    ``(comp, coord)`` axis order, adds ``(1 / d) * (tr_avg - tr_q) * I_d``,
    and preserves the local deviatoric part identically.
    """
    gradient = _as_real_float_array(u_grad, "u_grad")
    weights = _as_real_float_array(physical_weights, "physical_weights")
    if (
        gradient.ndim != 4
        or gradient.shape[1] < 1
        or gradient.shape[-1] != gradient.shape[-2]
        or gradient.shape[-1] < 1
    ):
        raise ValueError(
            "u_grad must have shape (cells, quadrature, d, d) with positive "
            "quadrature and dimension."
        )
    if weights.ndim != 2 or weights.shape != gradient.shape[:2]:
        raise ValueError(
            "physical_weights must have shape (cells, quadrature) matching u_grad."
        )
    dimension = gradient.shape[-1]
    cell_volume = _positive_cell_volumes(weights, "B-bar strain gradient")
    trace_q = jnp.trace(gradient, axis1=-2, axis2=-1)
    trace_avg = jnp.sum(weights * trace_q, axis=-1) / cell_volume
    correction = (trace_avg[:, None] - trace_q) / dimension
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=gradient.dtype),
        gradient.shape,
    )
    return gradient + correction[..., None, None] * identity


def b_bar_modified_basis_gradients(
    physical_gradients: ArrayLike,
    avg_gradients: ArrayLike,
    /,
) -> Array:
    r"""Build the Hughes (1980) B-bar modified gradient tensor ``G_bar``.

    Given ``physical_gradients`` of shape ``(c, q, i, d)`` and
    ``avg_gradients`` of shape ``(c, i, d)``, returns ``G_bar`` of shape
    ``(c, q, i, comp, row, col)`` = ``(c, q, i, d, d, d)`` with

    ``G_bar[c, q, i, a, r, s] = delta_{r,a} * g[c, q, i, s] + (1/d) * delta_{r,s} * (avg[c, i, a] - g[c, q, i, a])``.

    Contracting with local nodal displacements ``u[c, i, a]`` yields
    ``H_bar[c, q, r, s]`` whose symmetric part ``eps_bar`` satisfies
    ``tr(eps_bar) = div_avg(u)`` and ``dev(eps_bar) = dev(eps(u))``.
    """
    gradients = _as_real_float_array(physical_gradients, "physical_gradients")
    avg = _as_real_float_array(avg_gradients, "avg_gradients")
    if gradients.ndim != 4 or gradients.shape[1] < 1 or gradients.shape[3] < 1:
        raise ValueError(
            "physical_gradients must have shape (cells, quadrature, width, dimension) "
            "with positive quadrature and dimension."
        )
    expected_avg_shape = (gradients.shape[0], gradients.shape[2], gradients.shape[3])
    if avg.shape != expected_avg_shape:
        raise ValueError(
            f"avg_gradients must have shape {expected_avg_shape}; got {avg.shape}."
        )
    dimension = gradients.shape[-1]
    eye = jnp.eye(dimension, dtype=gradients.dtype)
    direct = ein.contract("ra,cqis->cqiars", eye, gradients)
    delta_grad = avg[:, None, :, :] - gradients
    volumetric = ein.contract("rs,cqia->cqiars", eye, delta_grad) / dimension
    return direct + volumetric


def b_bar_elasticity_stress_and_residual(
    gradient: ArrayLike,
    lame_lambda: ArrayLike,
    shear_modulus: ArrayLike,
    weights: ArrayLike,
    test_gradients: ArrayLike,
    avg_test_gradients: ArrayLike,
    /,
) -> tuple[Array, Array]:
    r"""Evaluate isotropic Hooke B-bar Cauchy stress and cell residual.

    Returns ``(stress, residual)`` where ``stress`` has shape ``(c, q, d, d)``
    and ``residual`` has shape ``(c, width, d)`` matching
    ``int B_bar^T sigma(eps_bar) dV``.
    """
    grad = _as_real_float_array(gradient, "gradient")
    weights_ = _as_real_float_array(weights, "weights")
    test_grad = _as_real_float_array(test_gradients, "test_gradients")
    avg_grad = _as_real_float_array(avg_test_gradients, "avg_test_gradients")
    if (
        grad.ndim != 4
        or grad.shape[1] < 1
        or grad.shape[-1] != grad.shape[-2]
        or grad.shape[-1] < 1
    ):
        raise ValueError(
            "gradient must have shape (cells, quadrature, d, d) with positive "
            "quadrature and dimension."
        )
    cells, quadrature, dimension, _ = grad.shape
    if weights_.shape != (cells, quadrature):
        raise ValueError(
            f"weights must have shape ({cells}, {quadrature}); got {weights_.shape}."
        )
    if (
        test_grad.ndim != 4
        or test_grad.shape[:2] != (cells, quadrature)
        or test_grad.shape[3] != dimension
    ):
        raise ValueError(
            f"test_gradients must have shape ({cells}, {quadrature}, width, {dimension}); "
            f"got {test_grad.shape}."
        )
    expected_avg_shape = (cells, test_grad.shape[2], dimension)
    if avg_grad.shape != expected_avg_shape:
        raise ValueError(
            f"avg_test_gradients must have shape {expected_avg_shape}; "
            f"got {avg_grad.shape}."
        )
    lambda_q = _broadcast_cell_quadrature_scalar(
        lame_lambda, cells, quadrature, grad.dtype, "lame_lambda"
    )
    mu_q = _broadcast_cell_quadrature_scalar(
        shear_modulus, cells, quadrature, grad.dtype, "shear_modulus"
    )

    h_bar = b_bar_strain_gradient(grad, weights_)
    strain_bar = 0.5 * (h_bar + jnp.swapaxes(h_bar, -1, -2))
    trace_bar = jnp.trace(strain_bar, axis1=-2, axis2=-1)
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=grad.dtype),
        strain_bar.shape,
    )
    stress = (lambda_q * trace_bar)[..., None, None] * identity + (2.0 * mu_q)[
        ..., None, None
    ] * strain_bar
    stress_trace = jnp.trace(stress, axis1=-2, axis2=-1)
    delta_test_grad = avg_grad[:, None, :, :] - test_grad
    residual = (
        ein.contract("cq,cqid,cqad->cia", weights_, test_grad, stress)
        + ein.contract("cq,cq,cqia->cia", weights_, stress_trace, delta_test_grad)
        / dimension
    )
    return stress, residual


def b_bar_elasticity_cell_stiffness(
    lame_lambda: ArrayLike,
    shear_modulus: ArrayLike,
    weights: ArrayLike,
    physical_gradients: ArrayLike,
    avg_gradients: ArrayLike,
    /,
) -> Array:
    r"""Assemble symmetric PSD B-bar element stiffness matrices ``K_e = int B_bar^T C B_bar dV``.

    Returns node-major local stiffness matrices of shape
    ``(cells, width * d, width * d)`` compatible with global vector-field DOF
    ordering ``dof * d + component``.
    """
    weights_ = _as_real_float_array(weights, "weights")
    gradients = _as_real_float_array(physical_gradients, "physical_gradients")
    avg = _as_real_float_array(avg_gradients, "avg_gradients")
    if gradients.ndim != 4 or gradients.shape[1] < 1 or gradients.shape[3] < 1:
        raise ValueError(
            "physical_gradients must have shape (cells, quadrature, width, dimension) "
            "with positive quadrature and dimension."
        )
    cells, quadrature, width_nodes, dimension = gradients.shape
    if weights_.shape != (cells, quadrature):
        raise ValueError(
            f"weights must have shape ({cells}, {quadrature}); got {weights_.shape}."
        )
    if avg.shape != (cells, width_nodes, dimension):
        raise ValueError(
            f"avg_gradients must have shape ({cells}, {width_nodes}, {dimension}); "
            f"got {avg.shape}."
        )
    _positive_cell_volumes(weights_, "B-bar elasticity cell stiffness")
    lambda_q = _broadcast_cell_quadrature_scalar(
        lame_lambda, cells, quadrature, gradients.dtype, "lame_lambda"
    )
    mu_q = _broadcast_cell_quadrature_scalar(
        shear_modulus, cells, quadrature, gradients.dtype, "shear_modulus"
    )

    eye = jnp.eye(dimension, dtype=gradients.dtype)
    volumetric_weight = jnp.sum(
        weights_ * (lambda_q + (2.0 / dimension) * mu_q),
        axis=-1,
    )
    volumetric = ein.contract("c,cia,cjb->ciajb", volumetric_weight, avg, avg)

    weighted_mu = weights_ * mu_q
    laplacian = ein.contract("cq,cqid,cqjd->cij", weighted_mu, gradients, gradients)
    shear_isotropic = ein.contract("ab,cij->ciajb", eye, laplacian)
    shear_cross = ein.contract("cq,cqib,cqja->ciajb", weighted_mu, gradients, gradients)
    shear_trace = (-2.0 / dimension) * ein.contract(
        "cq,cqia,cqjb->ciajb", weighted_mu, gradients, gradients
    )
    local = volumetric + shear_isotropic + shear_cross + shear_trace
    width = width_nodes * dimension
    return local.reshape((cells, width, width))


def f_bar_deformation_gradient(
    deformation_gradient: ArrayLike,
    physical_weights: ArrayLike,
    /,
    *,
    blend: float = 1.0,
) -> tuple[Array, Array]:
    r"""Compute F-bar rescaled deformation gradients (de Souza Neto et al. 1996).

    ``deformation_gradient`` has shape ``(cells, quadrature, d, d)`` with
    ``d in (2, 3)`` and ``physical_weights`` has shape ``(cells, quadrature)``.
    For admissible entries (``J_q > 0``, ``J_0 > 0``, ``J_bar > 0``, and
    finite), rescales ``F_bar = (J_bar / J_q) ** (1 / d) * F_q`` so
    ``det(F_bar_2D) = J_bar`` with exact plane strain ``F_bar_33 = 1`` in 2-D
    and ``det(F_bar_3D) = J_bar`` in 3-D. Inadmissible entries are mapped to
    ``NaN`` and are never repaired.
    """
    deformation = _as_real_float_array(deformation_gradient, "deformation_gradient")
    weights = _as_real_float_array(physical_weights, "physical_weights")
    if (
        deformation.ndim != 4
        or deformation.shape[1] < 1
        or deformation.shape[-2:] not in ((2, 2), (3, 3))
    ):
        raise ValueError(
            "F-bar deformation_gradient must have shape (cells, quadrature, d, d) "
            "with d in (2, 3)."
        )
    if weights.ndim != 2 or weights.shape != deformation.shape[:2]:
        raise ValueError(
            "F-bar physical_weights must have shape (cells, quadrature) matching "
            "deformation_gradient."
        )
    if isinstance(blend, bool) or not isinstance(blend, Real):
        raise TypeError("blend must be a real number in [0, 1].")
    blend_ = float(blend)
    if not math.isfinite(blend_) or not 0.0 <= blend_ <= 1.0:
        raise ValueError("blend must lie in [0, 1].")

    dimension = deformation.shape[-1]
    cell_volume = _positive_cell_volumes(weights, "F-bar deformation gradient")
    kinematics = finite_strain_kinematics(deformation)
    j_q = kinematics.jacobian
    j_0 = jnp.sum(weights * j_q, axis=-1) / cell_volume
    j_0_expanded = jnp.broadcast_to(j_0[:, None], j_q.shape)
    j_bar = blend_ * j_0_expanded + (1.0 - blend_) * j_q

    admissible = (
        kinematics.admissible
        & jnp.isfinite(j_0_expanded)
        & jnp.isfinite(j_bar)
        & (j_0_expanded > 0.0)
        & (j_bar > 0.0)
    )
    if blend_ == 0.0:
        scaled = deformation
    else:
        one = jnp.ones_like(j_q)
        safe_j_q = jnp.where(admissible, j_q, one)
        safe_j_bar = jnp.where(admissible, j_bar, one)
        scale = (safe_j_bar / safe_j_q) ** (1.0 / dimension)
        scaled = scale[..., None, None] * deformation
    f_bar = jnp.where(
        admissible[..., None, None],
        scaled,
        jnp.full_like(deformation, jnp.nan),
    )
    return f_bar, admissible


@final
class SpatialNeoHookeanModuli(StrictModule, NonTrainableState):
    """Spatially varying Neo-Hookean moduli backed by variational coefficients."""

    shear_modulus: VariationalCoefficient
    second_modulus: VariationalCoefficient
    second_kind: NeoHookeanSecondModulusKind = eqx.field(static=True)
    moduli_id: str = eqx.field(static=True)

    def __init__(
        self,
        shear_modulus: _CoefficientInput,
        second_modulus: _CoefficientInput,
        /,
        *,
        second_kind: NeoHookeanSecondModulusKind = "lame_lambda",
        shear_coefficient_id: str | None = None,
        second_coefficient_id: str | None = None,
    ) -> None:
        second_kind_ = parse(second_kind, NeoHookeanSecondModulusKind, "second_kind")
        shear = _coerce_spatial_modulus(
            shear_modulus, shear_coefficient_id, "shear_modulus"
        )
        second = _coerce_spatial_modulus(
            second_modulus, second_coefficient_id, "second_modulus"
        )
        if (
            shear.support_id is not None
            and second.support_id is not None
            and shear.support_id != second.support_id
        ):
            raise ValueError("Spatial Neo-Hookean moduli must share the same support_id.")
        if (
            shear.entity_set_id is not None
            and second.entity_set_id is not None
            and shear.entity_set_id != second.entity_set_id
        ):
            raise ValueError(
                "Spatial Neo-Hookean moduli must share the same entity_set_id."
            )
        if (
            shear.rule_id is not None
            and second.rule_id is not None
            and shear.rule_id != second.rule_id
        ):
            raise ValueError("Spatial Neo-Hookean moduli must share the same rule_id.")
        self.shear_modulus = shear
        self.second_modulus = second
        self.second_kind = second_kind_
        self.moduli_id = canonical_fingerprint(
            {
                "kind": "spatial-neo-hookean-moduli",
                "shear_modulus": shear.coefficient_id,
                "second_modulus": second.coefficient_id,
                "second_kind": second_kind_,
            }
        )

    def evaluate_lame_and_bulk(
        self,
        points: Array,
        args: object = None,
        /,
        *,
        entity_indices: Array | None = None,
        support_id: str | None = None,
        entity_set_id: str | None = None,
        rule_id: str | None = None,
    ) -> tuple[Array, Array, Array]:
        """Evaluate ``(shear_modulus, lame_lambda, bulk_modulus)`` at ``points``."""
        points_ = jnp.asarray(points)
        if points_.ndim < 1:
            raise ValueError("points must end in a spatial coordinate axis.")
        shear = _evaluate_spatial_modulus(
            self.shear_modulus,
            points_,
            args,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            name="shear_modulus",
        )
        second = _evaluate_spatial_modulus(
            self.second_modulus,
            points_,
            args,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
            name="second_modulus",
        )
        match self.second_kind:
            case "lame_lambda":
                lame_lambda = second
                bulk = lame_lambda + (2.0 / 3.0) * shear
            case "bulk_modulus":
                bulk = second
                lame_lambda = bulk - (2.0 / 3.0) * shear
            case _ as unreachable:
                assert_never(unreachable)
        return shear, lame_lambda, bulk


@final
class FBarHyperelasticKernel(StrictModule, NonTrainableState):
    """Cell-residual kernel for F-bar stabilized compressible Neo-Hookean solids."""

    parameters: NeoHookeanParameters | SpatialNeoHookeanModuli
    formulation: NeoHookeanFormulation = eqx.field(static=True)
    stabilization: FiniteElementVolumetricStabilizationPlan
    kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        parameters: NeoHookeanParameters | SpatialNeoHookeanModuli,
        /,
        *,
        formulation: NeoHookeanFormulation = "coupled_log",
        stabilization: FiniteElementVolumetricStabilizationPlan | None = None,
    ) -> None:
        if not isinstance(parameters, (NeoHookeanParameters, SpatialNeoHookeanModuli)):
            raise TypeError(
                "parameters must be NeoHookeanParameters or SpatialNeoHookeanModuli."
            )
        if isinstance(parameters, SpatialNeoHookeanModuli) and (
            parameters.shear_modulus.location != "point"
            or parameters.second_modulus.location != "point"
        ):
            raise ValueError(
                "FBarHyperelasticKernel requires point-located SpatialNeoHookeanModuli."
            )
        formulation_ = parse(formulation, NeoHookeanFormulation, "formulation")
        if stabilization is None:
            plan = FiniteElementVolumetricStabilizationPlan("f_bar")
        elif isinstance(stabilization, FiniteElementVolumetricStabilizationPlan):
            plan = stabilization
        else:
            raise TypeError(
                "stabilization must be FiniteElementVolumetricStabilizationPlan or None."
            )
        match plan.kind:
            case "f_bar":
                pass
            case "b_bar":
                raise ValueError(
                    "B-bar volumetric stabilization applies to small-strain linear "
                    "elasticity; use F-bar for finite-strain neo-Hookean hyperelasticity."
                )
            case "none":
                raise ValueError(
                    "FBarHyperelasticKernel requires an F-bar stabilization plan."
                )
            case _ as unreachable:
                assert_never(unreachable)

        if isinstance(parameters, NeoHookeanParameters):
            parameter_payload: dict[str, object] = {
                "kind": "neo-hookean-parameters",
                "shear_modulus": float(parameters.shear_modulus),
                "lame_lambda": float(parameters.lame_lambda),
            }
        else:
            parameter_payload = {
                "kind": "spatial-neo-hookean-moduli",
                "moduli_id": parameters.moduli_id,
            }
        self.parameters = parameters
        self.formulation = formulation_
        self.stabilization = plan
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "f-bar-hyperelastic-kernel",
                "parameters": parameter_payload,
                "formulation": formulation_,
                "stabilization_plan_id": plan.plan_id,
            }
        )

    def evaluate_residual(
        self,
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: FiniteElementExecutionContext,
        /,
        *,
        entity_indices: Array | None = None,
        support_id: str | None = None,
        entity_set_id: str | None = None,
        rule_id: str | None = None,
    ) -> Array:
        """Evaluate the F-bar cell residual with observed discretization identities."""
        del values, test_basis
        if len(gradients) != 1:
            raise ValueError("F-bar hyperelastic kernel expects exactly one input field.")
        # CellResidualAction passes gradients with trailing (coord, comp); transpose to
        # physical displacement gradient H[..., i, J] = du_i / dX_J.
        displacement_gradient = jnp.swapaxes(gradients[0], -1, -2)
        if displacement_gradient.ndim != 4 or displacement_gradient.shape[-2:] not in (
            (2, 2),
            (3, 3),
        ):
            raise ValueError(
                "F-bar hyperelastic displacement gradients must have shape "
                "(cells, quadrature, d, d) with d in (2, 3)."
            )
        dimension = displacement_gradient.shape[-1]
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=displacement_gradient.dtype),
            displacement_gradient.shape,
        )
        deformation = identity + displacement_gradient
        f_bar, admissible = f_bar_deformation_gradient(
            deformation,
            weights,
            blend=self.stabilization.f_bar_blend,
        )
        if isinstance(self.parameters, NeoHookeanParameters):
            shear = self.parameters.shear_modulus.astype(displacement_gradient.dtype)
            lame_lambda = self.parameters.lame_lambda.astype(displacement_gradient.dtype)
            bulk = self.parameters.bulk_modulus.astype(displacement_gradient.dtype)
        else:
            shear, lame_lambda, bulk = self.parameters.evaluate_lame_and_bulk(
                points,
                context.user_args,
                entity_indices=entity_indices,
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            )
            shear = shear.astype(displacement_gradient.dtype)
            lame_lambda = lame_lambda.astype(displacement_gradient.dtype)
            bulk = bulk.astype(displacement_gradient.dtype)
        match self.formulation:
            case "coupled_log":
                first_piola = neo_hookean_first_piola_from_moduli(
                    f_bar, shear, lame_lambda
                )
            case "decoupled_isochoric":
                first_piola = decoupled_neo_hookean_first_piola_from_moduli(
                    f_bar, shear, bulk
                )
            case _ as unreachable:
                assert_never(unreachable)
        piola_block = first_piola[..., :dimension, :dimension]
        piola_block = jnp.where(
            admissible[..., None, None],
            piola_block,
            jnp.full_like(piola_block, jnp.nan),
        )
        return ein.contract("cq,cqij,cqaj->cai", weights, piola_block, test_gradients)

    def __call__(
        self,
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: FiniteElementExecutionContext,
    ) -> Array:
        return self.evaluate_residual(
            values,
            gradients,
            points,
            weights,
            test_basis,
            test_gradients,
            context,
        )


__all__ = [
    "FBarHyperelasticKernel",
    "FiniteElementVolumetricStabilizationKind",
    "FiniteElementVolumetricStabilizationPlan",
    "NeoHookeanSecondModulusKind",
    "SpatialNeoHookeanModuli",
    "b_bar_elasticity_cell_stiffness",
    "b_bar_elasticity_stress_and_residual",
    "b_bar_modified_basis_gradients",
    "b_bar_strain_gradient",
    "cell_averaged_basis_gradients",
    "f_bar_deformation_gradient",
]
