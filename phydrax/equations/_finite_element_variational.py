#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import (
    assert_never,
    cast,
    final,
    get_args,
    Literal,
    Protocol,
    TYPE_CHECKING,
    TypeAlias,
    TypeGuard,
)

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike
from jaxtyping import PyTree

import phydrax.ein as ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._owned_programs import run_owned_program
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import (
    AbstractSideFluxEvaluator,
    BoundaryImposition,
    DiscretizationBundle,
    DiscretizationKey,
    DiscretizationRecord,
    DiscretizationRole,
    DofLayout,
    ImpositionKind,
    PreparedFluxAction,
    PreparedTraceAction,
    SideActionDescriptor,
    TensorDofLayout,
    TraceInverseEvidence,
)
from ..discretization._constraints import AbstractDiscreteDirichletConstraint
from ..discretization._local_variational import (
    AbstractPreparedLocalDiscretization,
)
from ..discretization.fem import (
    finite_element_hp_constraint,
    finite_element_hp_domains,
    FiniteElementDiscretization,
    FiniteElementHPEpoch,
    FiniteElementHPTraceConstraintPlan,
    FiniteElementLinearConstraint,
    FiniteElementRuntimeData,
    IntegrationDomain,
)
from ..discretization.fem._embedded import EmbeddedQuadrature
from ..dynamics import (
    DAEStructure,
    DifferentialAlgebraicSystem,
    SecondOrderDifferentialSystem,
)
from ..linalg import (
    AbstractLinearOperator,
    AbstractSparseLinearOperator,
    AbstractVectorSpace,
    adjoint,
    ArraySpace,
    assemble_diagonal,
    assemble_sparse,
    BandedLinearOperator,
    BlockDiagonalLinearOperator,
    BlockLinearOperator,
    BlockSpace,
    ComposedLinearOperator,
    ConstraintMap,
    DiagonalLinearOperator,
    DualSpace,
    EuclideanPairing,
    FunctionLinearOperator,
    IdentityLinearOperator,
    KernelCertificate,
    KroneckerLinearOperator,
    KroneckerSumLinearOperator,
    LinearSolvePolicy,
    LinearSubspace,
    LinearSystem,
    LocalBlockDiagonalLinearOperator,
    NullspacePolicy,
    OperatorProperties,
    PermutationLinearOperator,
    plan_sparse_assembly,
    prepare_sparse_assembly,
    PreparedSparseAssembly,
    ScaledLinearOperator,
    solve,
    SparseAssemblyPlan,
    SparseAssemblyPolicy,
    SumLinearOperator,
    TransposeLinearOperator,
    TriangularLinearOperator,
    TridiagonalLinearOperator,
    TwoSidedScaledLinearOperator,
)
from ..linalg.eigen import GeneralizedEigenproblem
from ..nonlinear import LaggedLinearSolveUpdate, NonlinearSystemProblem
from ..optim import MinimizationProblem
from ..sparse import (
    EdgeRelation,
    RelationAccumulation,
    RowRelation,
    SparseCoordinateOperator,
    SparseLinearMap,
)
from ..typing import checked, parse
from ..variational import (
    Functional,
    FunctionalEvaluation,
    LocalIntegralTerm,
)
from ._variational import (
    _CoefficientInput,
    _normalize_rules,
    _rule_id,
    BoundaryLoadAction,
    coefficient,
    DiffusionAction,
    IntegrationRule as ReferenceRule,
    MassAction,
    SourceAction,
    TensorDiffusionAction,
    VariationalActionDescriptor,
    VariationalCoefficient,
)


if TYPE_CHECKING:
    import scipy.sparse as sp

    from ..discretization.fem._generic import FiniteElementBlockGeometry
    from ..integration import (
        ReferenceCellData,
        ReferenceHexahedronRule,
        ReferenceIntervalRule,
        ReferencePrismRule,
        ReferencePyramidRule,
        ReferenceQuadrilateralRule,
        ReferenceTetrahedronRule,
        ReferenceTriangleRule,
    )
    from ..linalg import LinearSolveResult
    from .fem import (
        FiniteElementAuxiliaryEvaluation,
        FiniteElementDiagonalData,
        FiniteElementPreconditionerData,
    )
    from .fem._exterior_nitsche import (
        ExteriorNitscheAction,
        GhostPenaltyFacetAction,
    )
    from .fem._ir import LocalActionIR
    from .fem._kernels import KernelTable
    from .fem._tangent_assembly import PreparedFiniteElementTangent
    from .fem._volumetric import FiniteElementVolumetricStabilizationPlan
    from .fem._worksets import WorksetProgram


class _IdentifiedRuntime(Protocol):
    @property
    def runtime_id(self) -> str: ...


def _runtime_id(context: FiniteElementExecutionContext, /) -> str:
    # Every prepared local provider validates its own runtime data, which carries runtime_id.
    return cast(_IdentifiedRuntime, context.runtime).runtime_id


def _finite_element_runtime(
    context: FiniteElementExecutionContext, /
) -> FiniteElementRuntimeData:
    # FE providers reject any runtime that is not FiniteElementRuntimeData.
    return cast(FiniteElementRuntimeData, context.runtime)


def _reference_rule_data(rule: ReferenceRule, /) -> ReferenceCellData:
    from ..integration import reference_rule_data

    return reference_rule_data(rule)


def _interval_rule() -> ReferenceIntervalRule:
    from ..integration import ReferenceIntervalRule

    return ReferenceIntervalRule()


def _triangle_rule() -> ReferenceTriangleRule:
    from ..integration import ReferenceTriangleRule

    return ReferenceTriangleRule()


def _quadrilateral_rule() -> ReferenceQuadrilateralRule:
    from ..integration import ReferenceQuadrilateralRule

    return ReferenceQuadrilateralRule()


def _tetrahedron_rule() -> ReferenceTetrahedronRule:
    from ..integration import ReferenceTetrahedronRule

    return ReferenceTetrahedronRule()


def _hexahedron_rule() -> ReferenceHexahedronRule:
    from ..integration import ReferenceHexahedronRule

    return ReferenceHexahedronRule()


def _prism_rule() -> ReferencePrismRule:
    from ..integration import ReferencePrismRule

    return ReferencePrismRule()


def _pyramid_rule() -> ReferencePyramidRule:
    from ..integration import ReferencePyramidRule

    return ReferencePyramidRule()


def _default_rule(cell_kind: str, /) -> ReferenceRule:
    if cell_kind == "interval":
        return _interval_rule()
    if cell_kind == "triangle":
        return _triangle_rule()
    if cell_kind == "quadrilateral":
        return _quadrilateral_rule()
    if cell_kind == "tetrahedron":
        return _tetrahedron_rule()
    if cell_kind == "hexahedron":
        return _hexahedron_rule()
    if cell_kind == "prism":
        return _prism_rule()
    if cell_kind == "pyramid":
        return _pyramid_rule()
    if cell_kind.startswith(("simplex:", "tensor:")):
        from ..discretization._reference_cell import reference_cell_topology
        from ..integration import CubatureRule

        topology = reference_cell_topology(cell_kind)
        if cell_kind.startswith("simplex:"):
            return CubatureRule("simplex", 5, dimension=topology.dimension)
        return CubatureRule("tensor", 5, dimension=topology.dimension)
    raise ValueError(f"No finite-element rule exists for cell kind {cell_kind!r}.")


_UNIT_MASS_COEFFICIENT = coefficient(np.asarray(1.0))


class FiniteElementExecutionContext(StrictModule, NonTrainableState):
    """Dynamic geometry, time, lift, and user arguments for FE execution."""

    runtime: object
    time: Array
    lift: object
    lift_rate: object
    lift_acceleration: object
    metric_data: object
    user_args: object

    def __init__(
        self,
        runtime: object,
        /,
        *,
        time: ArrayLike = 0.0,
        lift: object = None,
        lift_rate: object = None,
        lift_acceleration: object = None,
        metric_data: object = None,
        user_args: object = None,
    ) -> None:
        self.runtime = runtime
        self.time = jnp.asarray(time)
        self.lift = None if lift is None else jax.tree.map(jnp.asarray, lift)
        self.lift_rate = (
            None if lift_rate is None else jax.tree.map(jnp.asarray, lift_rate)
        )
        self.lift_acceleration = (
            None
            if lift_acceleration is None
            else jax.tree.map(jnp.asarray, lift_acceleration)
        )
        self.metric_data = metric_data
        self.user_args = user_args


class FiniteElementExecutionPolicy(StrictModule, NonTrainableState):
    """Independent global realization, local-kernel, and reduction policy."""

    realization: str = eqx.field(static=True)
    local_kernel: str = eqx.field(static=True)
    accumulation: RelationAccumulation = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        realization: str = "sparse",
        local_kernel: str = "auto",
        accumulation: str = "fast",
    ) -> None:
        realization_ = str(realization)
        local_kernel_ = str(local_kernel)
        accumulation_ = str(accumulation)
        if realization_ not in ("matrix_free", "sparse"):
            raise ValueError("Unknown finite-element operator realization.")
        if local_kernel_ not in (
            "auto",
            "dense",
            "partial",
            "sum_factorized",
            "collocated",
        ):
            raise ValueError("Unknown finite-element local-kernel strategy.")
        if accumulation_ not in ("fast", "deterministic", "compensated"):
            raise ValueError("Unknown finite-element accumulation policy.")
        if realization_ == "sparse" and local_kernel_ in (
            "partial",
            "sum_factorized",
            "collocated",
        ):
            raise ValueError(
                "Sparse realization requires auto or dense local-kernel strategy."
            )
        self.realization = realization_
        self.local_kernel = local_kernel_
        self.accumulation = accumulation_
        self.policy_id = canonical_fingerprint(
            {
                "kind": "finite-element-execution-policy",
                "realization": realization_,
                "local_kernel": local_kernel_,
                "accumulation": accumulation_,
            }
        )


class CellResidualAction(StrictModule, NonTrainableState):
    """User-defined cell-local residual with explicit field dependencies."""

    field_name: str = eqx.field(static=True)
    input_fields: tuple[str, ...] = eqx.field(static=True)
    kernel: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        field_name: str,
        input_fields: Sequence[str],
        kernel: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        output = str(field_name)
        inputs = tuple(str(value) for value in input_fields)
        identifier = str(action_id)
        if not output or not inputs or any(not value for value in inputs):
            raise ValueError("Residual output/input field names must be non-empty.")
        if len(set(inputs)) != len(inputs):
            raise ValueError("Residual input field names must be unique.")
        if not callable(kernel) or not identifier:
            raise ValueError("Residual kernel and action_id are required.")
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "cell"
        ):
            raise ValueError("CellResidualAction requires a cell integration domain.")
        self.field_name = output
        self.input_fields = inputs
        self.kernel = kernel
        self.domain = domain
        self.rules = _normalize_rules(rules, allow_embedded=True)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        coefficients = (
            (self.kernel.lame_lambda, self.kernel.shear_modulus)
            if isinstance(self.kernel, LinearElasticityKernel)
            else ()
        )
        return VariationalActionDescriptor(
            "residual",
            "cell",
            (self.field_name,),
            self.input_fields,
            tuple(
                item
                for field in self.input_fields
                for item in ((field, "value"), (field, "grad"))
            ),
            provider_action_kind="cell-residual",
            coefficient_values=coefficients,
            evaluator=self.kernel,
            provider_offers=("native", "prepared-local"),
        )


def _coerce_elasticity_modulus(
    value: _CoefficientInput,
    name: str,
    /,
) -> VariationalCoefficient:
    if isinstance(value, bool) or (
        isinstance(value, (Array, np.ndarray)) and value.dtype == np.bool_
    ):
        raise TypeError(f"{name} must be a real scalar or VariationalCoefficient.")
    coeff = value if isinstance(value, VariationalCoefficient) else coefficient(value)
    if coeff.location not in ("point", "cell", "quadrature", "dof"):
        raise ValueError(
            f"{name} location must be 'point', 'cell', 'quadrature', or 'dof'; "
            f"got {coeff.location!r}."
        )
    if coeff.evaluator is None:
        if jnp.iscomplexobj(coeff.value) or not (
            jnp.issubdtype(coeff.value.dtype, jnp.floating)
            or jnp.issubdtype(coeff.value.dtype, jnp.integer)
        ):
            raise TypeError(f"{name} values must be real.")
        expected_ndim = {
            "point": 0,
            "cell": 1,
            "quadrature": 2,
            "dof": 1,
        }[coeff.location]
        if coeff.value.ndim != expected_ndim:
            raise ValueError(
                f"{name} with location {coeff.location!r} must have scalar field "
                f"rank {expected_ndim}; got shape {coeff.value.shape}."
            )
    return coeff


def _broadcast_elasticity_modulus(
    value: ArrayLike,
    point_shape: tuple[int, int],
    dtype: DTypeLike,
    name: str,
    /,
) -> Array:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar or cell/quadrature array.")
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array) or not (
        jnp.issubdtype(array.dtype, jnp.floating)
        or jnp.issubdtype(array.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must be a real scalar or cell/quadrature array.")
    array = array.astype(dtype)
    if array.shape == ():
        return jnp.broadcast_to(array, point_shape)
    if array.shape == (point_shape[0],):
        return jnp.broadcast_to(array[:, None], point_shape)
    if array.shape == point_shape:
        return array
    raise ValueError(
        f"{name} must evaluate to shape (), ({point_shape[0]},), or {point_shape}; "
        f"got {array.shape}."
    )


def _validate_elasticity_moduli(
    lam_q: Array,
    mu_q: Array,
    dimension: int,
    /,
    *,
    valid: Array | None = None,
) -> tuple[Array, Array]:
    bulk_q = lam_q + (2.0 / dimension) * mu_q
    invalid = ~jnp.isfinite(lam_q) | ~jnp.isfinite(mu_q) | (mu_q <= 0.0) | (bulk_q <= 0.0)
    if valid is not None:
        invalid = invalid & valid
    any_invalid = jnp.any(invalid)
    message = (
        "Linear elasticity moduli must be finite with shear_modulus > 0 and "
        "lame_lambda + (2 / d) * shear_modulus > 0."
    )
    return (
        eqx.error_if(lam_q, any_invalid, message),
        eqx.error_if(mu_q, any_invalid, message),
    )


def _hooke_stress(
    gradient: Array,
    lame_lambda: Array,
    shear_modulus: Array,
    /,
) -> Array:
    if gradient.shape[-1] != gradient.shape[-2]:
        raise ValueError("Linear elasticity requires square displacement gradients.")
    strain = 0.5 * (gradient + jnp.swapaxes(gradient, -1, -2))
    trace = jnp.trace(strain, axis1=-2, axis2=-1)
    leading = strain.shape[:-2]
    lam = jnp.broadcast_to(lame_lambda.astype(strain.dtype), leading)
    mu = jnp.broadcast_to(shear_modulus.astype(strain.dtype), leading)
    identity = jnp.broadcast_to(
        jnp.eye(strain.shape[-1], dtype=strain.dtype),
        strain.shape,
    )
    return (lam * trace)[..., None, None] * identity + (2.0 * mu)[
        ..., None, None
    ] * strain


def _hooke_cell_stiffness(
    lame_lambda: Array,
    shear_modulus: Array,
    weights: Array,
    gradients: Array,
    /,
) -> Array:
    dimension = gradients.shape[-1]
    eye = jnp.eye(dimension, dtype=gradients.dtype)
    weighted_lam = weights * lame_lambda
    weighted_mu = weights * shear_modulus
    volumetric = ein.contract("cq,cqia,cqjb->ciajb", weighted_lam, gradients, gradients)
    laplacian = ein.contract("cq,cqid,cqjd->cij", weighted_mu, gradients, gradients)
    shear_isotropic = ein.contract("ab,cij->ciajb", eye, laplacian)
    shear_cross = ein.contract("cq,cqib,cqja->ciajb", weighted_mu, gradients, gradients)
    local = volumetric + shear_isotropic + shear_cross
    width = local.shape[1] * dimension
    return local.reshape((local.shape[0], width, width))


@final
class LinearElasticityKernel(StrictModule, NonTrainableState):
    """Isotropic Hooke cell residual ``sigma = lambda tr(eps) I + 2 mu eps``.

    Supports scalar constants, spatially varying ``VariationalCoefficient``
    moduli (``point``, ``cell``, ``quadrature``, and ``dof`` locations), and
    optional Hughes (1980) B-bar volumetric stabilization. The residual program
    and structural sparse lowering share the same constitutive law and
    stabilization, so the assembled sparse operator is the residual's exact
    Jacobian. Displacement gradients carry ``(..., coordinate, component)``
    axes, the layout finite-element residual programs pass to cell kernels.
    """

    lame_lambda: VariationalCoefficient
    shear_modulus: VariationalCoefficient
    stabilization: FiniteElementVolumetricStabilizationPlan | None
    kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        lame_lambda: _CoefficientInput,
        shear_modulus: _CoefficientInput,
        /,
        *,
        stabilization: FiniteElementVolumetricStabilizationPlan | None = None,
    ) -> None:
        from .fem._volumetric import FiniteElementVolumetricStabilizationPlan

        lambda_ = _coerce_elasticity_modulus(lame_lambda, "lame_lambda")
        mu = _coerce_elasticity_modulus(shear_modulus, "shear_modulus")
        if stabilization is not None:
            if not isinstance(stabilization, FiniteElementVolumetricStabilizationPlan):
                raise TypeError(
                    "stabilization must be FiniteElementVolumetricStabilizationPlan or None."
                )
            match stabilization.kind:
                case "none" | "b_bar":
                    pass
                case "f_bar":
                    raise ValueError(
                        "F-bar volumetric stabilization applies to finite-strain "
                        "hyperelasticity; use B-bar for linear elasticity."
                    )
                case _ as unreachable:
                    assert_never(unreachable)
        payload: dict[str, object] = {
            "kind": "linear-elasticity-kernel",
            "lame_lambda": lambda_.coefficient_id,
            "shear_modulus": mu.coefficient_id,
        }
        if stabilization is not None and stabilization.kind != "none":
            payload["stabilization_plan_id"] = stabilization.plan_id
        self.lame_lambda = lambda_
        self.shear_modulus = mu
        self.stabilization = stabilization
        self.kernel_id = canonical_fingerprint(payload)

    def stress(self, gradient: Array, /) -> Array:
        """Stress ``(..., component, coordinate)`` of a displacement gradient."""
        if not (self.lame_lambda.constant and self.shear_modulus.constant):
            raise ValueError(
                "LinearElasticityKernel.stress requires constant scalar moduli; "
                "spatially varying moduli require pointwise evaluation."
            )
        return _hooke_stress(gradient, self.lame_lambda.value, self.shear_modulus.value)

    def stiffness_tensor(self, dimension: int, dtype: DTypeLike, /) -> Array:
        """``C[a, d, e, b]``: stress ``(a, d)`` of the unit gradient ``(e, b)``."""
        size = int(dimension)
        unit = jnp.eye(size * size, dtype=dtype).reshape((size, size, size, size))
        return jnp.moveaxis(self.stress(unit), (0, 1), (2, 3))

    def cell_residual_from_moduli(
        self,
        gradient: Array,
        lame_lambda: ArrayLike,
        shear_modulus: ArrayLike,
        weights: Array,
        test_gradients: Array,
        /,
        *,
        valid: Array | None = None,
    ) -> Array:
        """Evaluate Hooke or B-bar cell residual given pointwise moduli."""
        if gradient.ndim != 4 or gradient.shape[-1] != gradient.shape[-2]:
            raise ValueError(
                "Linear elasticity requires displacement gradients of shape "
                "(cells, quadrature, d, d)."
            )
        dimension = gradient.shape[-1]
        point_shape = (weights.shape[0], weights.shape[1])
        lam_q = _broadcast_elasticity_modulus(
            lame_lambda, point_shape, gradient.dtype, "lame_lambda"
        )
        mu_q = _broadcast_elasticity_modulus(
            shear_modulus, point_shape, gradient.dtype, "shear_modulus"
        )
        lam_q, mu_q = _validate_elasticity_moduli(lam_q, mu_q, dimension, valid=valid)
        if valid is not None:
            one = jnp.asarray(1.0, dtype=gradient.dtype)
            lam_q = jnp.where(valid, lam_q, one)
            mu_q = jnp.where(valid, mu_q, one)
        if self.stabilization is not None and self.stabilization.kind == "b_bar":
            from .fem._volumetric import (
                b_bar_elasticity_stress_and_residual,
                cell_averaged_basis_gradients,
            )

            avg_gradients = cell_averaged_basis_gradients(test_gradients, weights)
            _, residual = b_bar_elasticity_stress_and_residual(
                gradient,
                lam_q,
                mu_q,
                weights,
                test_gradients,
                avg_gradients,
            )
            return residual
        stress = _hooke_stress(gradient, lam_q, mu_q)
        return ein.contract("cq,cqid,cqad->cia", weights, test_gradients, stress)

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
        del values, test_basis
        if len(gradients) != 1:
            raise ValueError("LinearElasticityKernel expects exactly one input field.")
        lam_values = self.lame_lambda.evaluate(points, context)
        mu_values = self.shear_modulus.evaluate(points, context)
        return self.cell_residual_from_moduli(
            gradients[0],
            lam_values,
            mu_values,
            weights,
            test_gradients,
        )


class PairwiseVolumeFluxAction(StrictModule, NonTrainableState):
    """Collocated tensor-cell flux differencing from a symmetric two-point flux."""

    field_name: str = eqx.field(static=True)
    kernel: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        field_name: str,
        kernel: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not callable(kernel) or not identifier:
            raise ValueError(
                "Pairwise volume-flux field, kernel, and action_id are required."
            )
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "cell"
        ):
            raise ValueError("PairwiseVolumeFluxAction requires a cell domain.")
        self.field_name = field
        self.kernel = kernel
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "pairwise-volume-flux",
            "cell",
            (self.field_name,),
            (self.field_name,),
            ((self.field_name, "value"),),
            provider_action_kind="pairwise-volume-flux",
            evaluator=self.kernel,
        )


class InteriorFacetAction(StrictModule, NonTrainableState):
    """Two-sided multi-field numerical flux density over interior facets."""

    output_field_name: str = eqx.field(static=True)
    input_field_names: tuple[str, ...] = eqx.field(static=True)
    kernel: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        output_field_name: str,
        input_field_names: Sequence[str],
        kernel: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        output = str(output_field_name)
        inputs = tuple(str(field) for field in input_field_names)
        identifier = str(action_id)
        if (
            not output
            or not inputs
            or any(not field for field in inputs)
            or len(set(inputs)) != len(inputs)
            or not callable(kernel)
            or not identifier
        ):
            raise ValueError(
                "Interior facet output, inputs, kernel, and action ID are required."
            )
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "interior_facet"
        ):
            raise ValueError("InteriorFacetAction requires an interior-facet domain.")
        self.output_field_name = output
        self.input_field_names = inputs
        self.kernel = kernel
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "residual",
            "interior_facet",
            (self.output_field_name,),
            self.input_field_names,
            tuple(
                item
                for field in self.input_field_names
                for item in ((field, "jump"), (field, "average"))
            ),
            provider_action_kind="interior-facet",
            evaluator=self.kernel,
        )


class ExteriorFacetAction(StrictModule, NonTrainableState):
    """One-sided multi-field numerical flux over exterior facets."""

    output_field_name: str = eqx.field(static=True)
    input_field_names: tuple[str, ...] = eqx.field(static=True)
    kernel: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        output_field_name: str,
        input_field_names: Sequence[str],
        kernel: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        output = str(output_field_name)
        inputs = tuple(str(field) for field in input_field_names)
        identifier = str(action_id)
        if (
            not output
            or not inputs
            or any(not field for field in inputs)
            or len(set(inputs)) != len(inputs)
            or not callable(kernel)
            or not identifier
        ):
            raise ValueError(
                "Exterior facet output, inputs, kernel, and action ID are required."
            )
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "exterior_facet"
        ):
            raise ValueError("ExteriorFacetAction requires an exterior-facet domain.")
        self.output_field_name = output
        self.input_field_names = inputs
        self.kernel = kernel
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "residual",
            "exterior_facet",
            (self.output_field_name,),
            self.input_field_names,
            tuple((field, "value") for field in self.input_field_names),
            provider_action_kind="exterior-facet",
            evaluator=self.kernel,
        )


SIPGBoundaryKind: TypeAlias = Literal["dirichlet", "neumann", "robin"]


class SIPGPenaltyPolicy(StrictModule, NonTrainableState):
    """Explicit symmetric interior-penalty scaling policy."""

    factor: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(self, factor: float, /) -> None:
        factor_ = float(factor)
        if not np.isfinite(factor_) or factor_ <= 0.0:
            raise ValueError("SIPG penalty factor must be positive and finite.")
        self.factor = factor_
        self.policy_id = canonical_fingerprint(
            {
                "kind": "sipg-penalty-policy",
                "factor": factor_,
                "degree_rule": "maximum",
                "height_rule": "harmonic-normal-height",
                "coefficient_rule": "harmonic",
            }
        )

    def evaluate(
        self,
        plus_order: ArrayLike,
        minus_order: ArrayLike,
        plus_height: ArrayLike,
        minus_height: ArrayLike,
        plus_diffusivity: ArrayLike,
        minus_diffusivity: ArrayLike,
        /,
    ) -> Array:
        p_plus = jnp.asarray(plus_order)
        p_minus = jnp.asarray(minus_order)
        h_plus = jnp.asarray(plus_height)
        h_minus = jnp.asarray(minus_height)
        k_plus = jnp.asarray(plus_diffusivity)
        k_minus = jnp.asarray(minus_diffusivity)
        invalid = (
            ~jnp.isfinite(h_plus)
            | ~jnp.isfinite(h_minus)
            | ~jnp.isfinite(k_plus)
            | ~jnp.isfinite(k_minus)
            | (h_plus <= 0.0)
            | (h_minus <= 0.0)
            | (k_plus <= 0.0)
            | (k_minus <= 0.0)
        )
        h_facet = 2.0 * h_plus * h_minus / (h_plus + h_minus)
        k_hat = 2.0 * k_plus * k_minus / (k_plus + k_minus)
        order = jnp.maximum(p_plus, p_minus)
        penalty = self.factor * order**2 * k_hat / h_facet
        return eqx.error_if(
            penalty,
            jnp.any(invalid | ~jnp.isfinite(penalty) | (penalty <= 0.0)),
            "SIPG penalty evidence must be positive and finite.",
        )


class SIPGBoundaryCondition(StrictModule, NonTrainableState):
    """One explicit exterior SIPG boundary declaration."""

    kind: SIPGBoundaryKind = eqx.field(static=True)
    domain: IntegrationDomain
    value: VariationalCoefficient
    robin_coefficient: VariationalCoefficient | None
    penalty_policy: SIPGPenaltyPolicy | None
    condition_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: SIPGBoundaryKind,
        domain: IntegrationDomain,
        value: VariationalCoefficient | ArrayLike | Callable,
        /,
        *,
        robin_coefficient: VariationalCoefficient | ArrayLike | Callable | None = None,
        penalty_policy: SIPGPenaltyPolicy | None = None,
    ) -> None:
        kind = parse(kind, SIPGBoundaryKind, "kind")
        if not isinstance(domain, IntegrationDomain) or domain.kind != "exterior_facet":
            raise ValueError("SIPG boundary conditions require an exterior-facet domain.")
        if penalty_policy is not None and not isinstance(
            penalty_policy, SIPGPenaltyPolicy
        ):
            raise TypeError("penalty_policy must be SIPGPenaltyPolicy or None.")
        value_ = (
            value if isinstance(value, VariationalCoefficient) else coefficient(value)
        )
        robin = (
            robin_coefficient
            if isinstance(robin_coefficient, VariationalCoefficient)
            else (None if robin_coefficient is None else coefficient(robin_coefficient))
        )
        if kind == "robin" and robin is None:
            raise ValueError("Robin SIPG data require a boundary coefficient.")
        if kind != "robin" and robin is not None:
            raise ValueError("Only Robin SIPG data accept a boundary coefficient.")
        if kind != "dirichlet" and penalty_policy is not None:
            raise ValueError("Only Dirichlet SIPG data accept a penalty override.")
        self.kind = kind
        self.domain = domain
        self.value = value_
        self.robin_coefficient = robin
        self.penalty_policy = penalty_policy
        self.condition_id = canonical_fingerprint(
            {
                "kind": "sipg-boundary-condition",
                "boundary_kind": kind,
                "domain": domain.domain_id,
                "value": value_.coefficient_id,
                "robin": None if robin is None else robin.coefficient_id,
                "penalty": (None if penalty_policy is None else penalty_policy.policy_id),
            }
        )


class SIPGFacetAction(StrictModule, NonTrainableState):
    """Executable SIPG interior or exterior facet action."""

    field_name: str = eqx.field(static=True)
    diffusivity: VariationalCoefficient
    penalty_policy: SIPGPenaltyPolicy
    boundary: SIPGBoundaryCondition | None
    domain: IntegrationDomain
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        field_name: str,
        diffusivity: VariationalCoefficient | ArrayLike | Callable,
        penalty_policy: SIPGPenaltyPolicy,
        domain: IntegrationDomain,
        /,
        *,
        boundary: SIPGBoundaryCondition | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not identifier:
            raise ValueError("SIPG field and term IDs must be non-empty.")
        expected_kind = "interior_facet" if boundary is None else "exterior_facet"
        if domain.kind != expected_kind:
            raise ValueError(f"SIPG facet term requires a {expected_kind} domain.")
        if boundary is not None and (
            not isinstance(boundary, SIPGBoundaryCondition)
            or boundary.domain.domain_id != domain.domain_id
        ):
            raise ValueError("SIPG boundary data must match the facet term domain.")
        self.field_name = field
        self.diffusivity = (
            diffusivity
            if isinstance(diffusivity, VariationalCoefficient)
            else coefficient(diffusivity)
        )
        self.penalty_policy = penalty_policy
        self.boundary = boundary
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        coefficients = [self.diffusivity]
        if self.boundary is not None:
            coefficients.append(self.boundary.value)
            if self.boundary.robin_coefficient is not None:
                coefficients.append(self.boundary.robin_coefficient)
        return VariationalActionDescriptor(
            "residual",
            self.domain.kind,
            (self.field_name,),
            (self.field_name,),
            (
                (self.field_name, "jump"),
                (self.field_name, "average"),
                (self.field_name, "grad"),
                (self.field_name, "normal-trace"),
            ),
            provider_action_kind="sipg-facet",
            coefficient_values=coefficients,
        )


class CellEnergyAction(StrictModule, NonTrainableState):
    """Cell-local scalar energy differentiated into one field residual."""

    field_name: str = eqx.field(static=True)
    density: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        field_name: str,
        density: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not callable(density) or not identifier:
            raise ValueError("Energy field, density, and term ID are required.")
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "cell"
        ):
            raise ValueError("CellEnergyAction requires a cell domain.")
        self.field_name = field
        self.density = density
        self.domain = domain
        self.rules = _normalize_rules(rules, allow_embedded=True)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "energy",
            "cell",
            (self.field_name,),
            (self.field_name,),
            ((self.field_name, "value"), (self.field_name, "grad")),
            provider_action_kind="cell-energy",
            evaluator=self.density,
            provider_offers=("prepared-local",),
        )


class LocalFunctionalAction(StrictModule, NonTrainableState):
    """One local functional term differentiated into all active field residuals."""

    term: LocalIntegralTerm
    field_bindings: tuple[tuple[str, str], ...] = eqx.field(static=True)
    variable_fields: tuple[str, ...] = eqx.field(static=True)
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        term: LocalIntegralTerm,
        field_bindings: Mapping[str, str],
        variable_fields: Sequence[str],
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        bindings = tuple(
            (spec.field_name, str(field_bindings[spec.field_name]))
            for spec in term.fields
        )
        if any(not field for _, field in bindings):
            raise ValueError("Functional field bindings must be non-empty.")
        variables = tuple(str(field) for field in variable_fields)
        bound_fields = {field for _, field in bindings}
        if not variables or any(field not in bound_fields for field in variables):
            raise ValueError(
                "Functional variable fields must be non-empty bound input fields."
            )
        if len(set(variables)) != len(variables):
            raise ValueError("Functional variable fields must be unique.")
        if domain is not None and (
            not isinstance(domain, IntegrationDomain)
            or domain.kind not in ("cell", "exterior_facet")
        ):
            raise ValueError(
                "LocalFunctionalAction requires a cell or exterior-facet domain."
            )
        if (
            domain is not None
            and domain.kind == "exterior_facet"
            and any(spec.gradient for spec in term.fields)
        ):
            raise ValueError(
                "Exterior functional terms currently support value jets only."
            )
        if term.normal and (domain is None or domain.kind != "exterior_facet"):
            raise ValueError(
                "Functional normal requests require an exterior-facet domain."
            )
        identifier = str(action_id)
        if not identifier:
            raise ValueError("Functional action_id must be non-empty.")
        self.term = term
        self.field_bindings = bindings
        self.variable_fields = variables
        self.domain = domain
        self.rules = _normalize_rules(
            rules,
            allow_embedded=(domain is None or domain.kind == "cell"),
        )
        self.action_id = identifier

    @property
    def input_fields(self) -> tuple[str, ...]:
        return tuple(field for _, field in self.field_bindings)

    @property
    def output_fields(self) -> tuple[str, ...]:
        return self.variable_fields

    @property
    def semantic_to_field(self) -> dict[str, str]:
        return dict(self.field_bindings)

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        bindings = dict(self.field_bindings)
        operators = tuple(
            item
            for specification in self.term.fields
            for item in (
                ((bindings[specification.field_name], "value"),)
                if specification.value and not specification.gradient
                else (
                    ((bindings[specification.field_name], "grad"),)
                    if specification.gradient and not specification.value
                    else (
                        (bindings[specification.field_name], "value"),
                        (bindings[specification.field_name], "grad"),
                    )
                )
            )
        )
        return VariationalActionDescriptor(
            "functional",
            "cell",
            self.output_fields,
            self.input_fields,
            operators,
            provider_action_kind="functional",
            evaluator=self.term.density,
            provider_offers=("prepared-local",),
        )


class CellBilinearAction(StrictModule, NonTrainableState):
    """User-provided cell-local matrix over one field."""

    field_name: str = eqx.field(static=True)
    kernel: Callable
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...]
    action_id: str = eqx.field(static=True)

    def __init__(
        self,
        field_name: str,
        kernel: Callable,
        /,
        *,
        domain: IntegrationDomain | None = None,
        rules: Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]] = (),
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not callable(kernel) or not identifier:
            raise ValueError("Bilinear field, kernel, and term ID are required.")
        if domain is not None and (
            not isinstance(domain, IntegrationDomain) or domain.kind != "cell"
        ):
            raise ValueError("CellBilinearAction requires a cell domain.")
        self.field_name = field
        self.kernel = kernel
        self.domain = domain
        self.rules = _normalize_rules(rules)
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "bilinear",
            "cell",
            (self.field_name,),
            (self.field_name,),
            ((self.field_name, "value"), (self.field_name, "grad")),
            provider_action_kind="cell-bilinear",
            evaluator=self.kernel,
        )


class PreparedOperatorAction(StrictModule, NonTrainableState):
    """One prepared global linear action scheduled by a finite-element form."""

    field_name: str = eqx.field(static=True)
    operator: AbstractLinearOperator
    domain: IntegrationDomain | None
    rules: tuple[tuple[str, ReferenceRule], ...] = eqx.field(static=True)
    action_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        field_name: str,
        operator: AbstractLinearOperator,
        /,
        *,
        domain: IntegrationDomain | None = None,
        action_id: str,
    ) -> None:
        field = str(field_name)
        identifier = str(action_id)
        if not field or not identifier:
            raise ValueError("Operator action field and term IDs must be non-empty.")
        if domain is not None and domain.kind != "cell":
            raise ValueError("PreparedOperatorAction requires a cell domain.")
        self.field_name = field
        self.operator = operator
        self.domain = domain
        self.rules = ()
        self.action_id = identifier

    @property
    def descriptor(self) -> VariationalActionDescriptor:
        return VariationalActionDescriptor(
            "bilinear",
            "cell",
            (self.field_name,),
            (self.field_name,),
            ((self.field_name, "value"),),
            provider_action_kind="operator-action",
        )


type FiniteElementAction = (
    DiffusionAction
    | TensorDiffusionAction
    | MassAction
    | SourceAction
    | BoundaryLoadAction
    | CellResidualAction
    | PairwiseVolumeFluxAction
    | InteriorFacetAction
    | ExteriorFacetAction
    | ExteriorNitscheAction
    | GhostPenaltyFacetAction
    | SIPGFacetAction
    | CellEnergyAction
    | LocalFunctionalAction
    | CellBilinearAction
    | PreparedOperatorAction
)


def _action_output_fields(term: FiniteElementAction, /) -> tuple[str, ...]:
    if isinstance(term, LocalFunctionalAction):
        return term.output_fields
    if isinstance(term, (InteriorFacetAction, ExteriorFacetAction)):
        return (term.output_field_name,)
    return (term.field_name,)


def _action_input_fields(term: FiniteElementAction, /) -> tuple[str, ...]:
    if isinstance(term, (CellResidualAction, LocalFunctionalAction)):
        return term.input_fields
    if isinstance(term, (InteriorFacetAction, ExteriorFacetAction)):
        return term.input_field_names
    return (term.field_name,)


def _cell_action_kind_and_coefficient(
    term: FiniteElementAction, /
) -> tuple[str, str | None] | None:
    from .fem._volumetric import FBarHyperelasticKernel

    match term:
        case TensorDiffusionAction():
            return "tensor-diffusion", term.diffusivity.coefficient_id
        case DiffusionAction():
            return "diffusion", term.diffusivity.coefficient_id
        case MassAction():
            return "mass", term.coefficient.coefficient_id
        case SourceAction():
            return "source", term.source.coefficient_id
        case BoundaryLoadAction():
            return "boundary-load", term.load.coefficient_id
        case CellResidualAction():
            coeff_id = (
                term.kernel.kernel_id
                if isinstance(
                    term.kernel, (LinearElasticityKernel, FBarHyperelasticKernel)
                )
                else None
            )
            return "cell-residual", coeff_id
        case CellEnergyAction():
            return "cell-energy", None
        case LocalFunctionalAction():
            return "functional", term.term.term_id
        case CellBilinearAction():
            return "cell-bilinear", None
        case _:
            return None


def _facet_or_operator_kind_and_coefficient(
    term: FiniteElementAction, /
) -> tuple[str, str | None]:
    from .fem._exterior_nitsche import (
        ExteriorNitscheAction,
        GhostPenaltyFacetAction,
    )

    match term:
        case PairwiseVolumeFluxAction():
            return "pairwise-volume-flux", None
        case InteriorFacetAction():
            return "interior-facet", None
        case ExteriorFacetAction():
            return "exterior-facet", None
        case ExteriorNitscheAction():
            return "exterior-nitsche", term.penalty.coefficient_id
        case GhostPenaltyFacetAction():
            return "ghost-penalty-facet", term.penalty.coefficient_id
        case SIPGFacetAction():
            return "sipg-facet", term.diffusivity.coefficient_id
        case PreparedOperatorAction():
            return "operator-action", term.operator.operator_id
        case _:
            raise TypeError("Unsupported finite-element action.")


def _exterior_nitsche_action_payload(term: ExteriorNitscheAction, /) -> dict[str, object]:
    from .fem._exterior_nitsche import NitscheNormalProjector

    return {
        "flux_id": term.flux_id,
        "variant": term.variant,
        "symmetry_tangent": term.symmetry_tangent,
        "target_value": term.target_value.coefficient_id,
        "projector": (
            None
            if term.projector is None
            else (
                term.projector.projector_id
                if isinstance(term.projector, NitscheNormalProjector)
                else term.projector.coefficient_id
            )
        ),
        "surface_quadrature": (
            None
            if term.surface_quadrature is None
            else term.surface_quadrature.quadrature_id
        ),
        "diffuse_plan": (
            None if term.diffuse_plan is None else term.diffuse_plan.plan_id
        ),
        "diffuse_sdf": (
            None if term.diffuse_sdf is None else array_tree_fingerprint(term.diffuse_sdf)
        ),
        "support_weight": (
            None if term.support_weight is None else term.support_weight.coefficient_id
        ),
    }


def _action_payload(term: FiniteElementAction, /) -> dict[str, object]:
    from .fem._exterior_nitsche import (
        ExteriorNitscheAction,
        GhostPenaltyFacetAction,
    )

    resolved = _cell_action_kind_and_coefficient(term)
    kind, coefficient_id = (
        _facet_or_operator_kind_and_coefficient(term) if resolved is None else resolved
    )
    payload: dict[str, object] = {
        "kind": kind,
        "action_id": term.action_id,
        "output_fields": list(_action_output_fields(term)),
        "coefficient_id": coefficient_id,
        "input_fields": list(_action_input_fields(term)),
        "domain_id": None if term.domain is None else term.domain.domain_id,
        "rules": [[block_name, _rule_id(rule)] for block_name, rule in term.rules],
        "penalty_policy": (
            term.penalty_policy.policy_id if isinstance(term, SIPGFacetAction) else None
        ),
        "boundary": (
            None
            if not isinstance(term, SIPGFacetAction) or term.boundary is None
            else term.boundary.condition_id
        ),
    }
    if isinstance(term, TensorDiffusionAction):
        payload["tensor_axes"] = list(term.tensor_axes)
        payload["operator_properties"] = {
            "self_adjoint": term.properties.self_adjoint,
            "positive_definite": term.properties.positive_definite,
            "positive_semidefinite": term.properties.positive_semidefinite,
            "evidence": list(term.properties.evidence),
        }
    elif isinstance(term, ExteriorNitscheAction):
        payload.update(_exterior_nitsche_action_payload(term))
    elif isinstance(term, GhostPenaltyFacetAction):
        payload["order"] = term.order
    return payload


class FiniteElementForm(StrictModule, NonTrainableState):
    form_id: str = eqx.field(static=True)
    field_names: tuple[str, ...] = eqx.field(static=True)
    actions: tuple[FiniteElementAction, ...]
    declared_properties: OperatorProperties
    auxiliary_evaluator: Callable | None
    auxiliary_id: str | None = eqx.field(static=True)
    functional: Functional | None

    def __init__(
        self,
        form_id: str,
        field_name: str | Sequence[str],
        actions: Sequence[FiniteElementAction],
        /,
        *,
        properties: OperatorProperties | None = None,
        auxiliary_evaluator: Callable | None = None,
        auxiliary_id: str | None = None,
        functional: Functional | None = None,
    ) -> None:
        identifier = str(form_id)
        fields = (
            (str(field_name),)
            if isinstance(field_name, str)
            else tuple(str(value) for value in field_name)
        )
        action_values = tuple(actions)
        properties_ = OperatorProperties() if properties is None else properties
        if not isinstance(properties_, OperatorProperties):
            raise TypeError("properties must be OperatorProperties or None.")
        if (auxiliary_evaluator is None) != (auxiliary_id is None):
            raise ValueError(
                "Form auxiliary evaluator and explicit identity must be supplied together."
            )
        if auxiliary_evaluator is not None and not callable(auxiliary_evaluator):
            raise TypeError("auxiliary_evaluator must be callable or None.")
        auxiliary_identifier = None if auxiliary_id is None else str(auxiliary_id)
        if auxiliary_identifier == "":
            raise ValueError("auxiliary_id must be non-empty when supplied.")
        if not identifier or not fields or any(not field for field in fields):
            raise ValueError("Finite-element form and field IDs must be non-empty.")
        if len(set(fields)) != len(fields):
            raise ValueError("Finite-element form field names must be unique.")
        if not action_values:
            raise ValueError("FiniteElementForm requires at least one action.")
        from .fem._exterior_nitsche import (
            ExteriorNitscheAction,
            GhostPenaltyFacetAction,
        )

        if not all(
            isinstance(
                action,
                (
                    DiffusionAction,
                    TensorDiffusionAction,
                    MassAction,
                    SourceAction,
                    BoundaryLoadAction,
                    CellResidualAction,
                    PairwiseVolumeFluxAction,
                    InteriorFacetAction,
                    ExteriorFacetAction,
                    ExteriorNitscheAction,
                    GhostPenaltyFacetAction,
                    SIPGFacetAction,
                    CellEnergyAction,
                    LocalFunctionalAction,
                    CellBilinearAction,
                    PreparedOperatorAction,
                ),
            )
            for action in action_values
        ):
            raise TypeError("FiniteElementForm contains an unsupported action type.")
        if any(
            output not in fields
            for action in action_values
            for output in _action_output_fields(action)
        ):
            raise ValueError("Every form action output must be a declared field.")
        if any(
            input_field not in fields
            for action in action_values
            for input_field in _action_input_fields(action)
        ):
            raise ValueError("Every form action input must be a declared field.")
        functional_ = functional
        if functional_ is not None:
            if not isinstance(functional_, Functional):
                raise TypeError("functional must be variational.Functional or None.")
            functional_actions = tuple(
                action
                for action in action_values
                if isinstance(action, LocalFunctionalAction)
            )
            if len(functional_actions) != len(action_values):
                raise ValueError(
                    "A functional finite-element form may contain only LocalFunctionalAction values."
                )
            if tuple(action.term.term_id for action in functional_actions) != tuple(
                term.term_id for term in functional_.terms
            ):
                raise ValueError(
                    "Functional actions must match functional terms in declared order."
                )
        action_ids = tuple(action.action_id for action in action_values)
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("Finite-element form action IDs must be unique.")
        self.form_id = canonical_fingerprint(
            {
                "kind": "finite-element-form",
                "declared_id": identifier,
                "field_names": list(fields),
                "actions": [_action_payload(action) for action in action_values],
                "properties": {
                    "diagonal": properties_.diagonal,
                    "triangular": properties_.triangular,
                    "self_adjoint": properties_.self_adjoint,
                    "positive_definite": properties_.positive_definite,
                    "positive_semidefinite": properties_.positive_semidefinite,
                    "block_diagonal": properties_.block_diagonal,
                    "rank": properties_.rank,
                    "evidence": [list(item) for item in properties_.evidence],
                },
                "auxiliary": auxiliary_identifier,
                "functional": (
                    None if functional_ is None else functional_.functional_id
                ),
            }
        )
        self.field_names = fields
        self.actions = action_values
        self.declared_properties = properties_
        self.auxiliary_evaluator = auxiliary_evaluator
        self.auxiliary_id = auxiliary_identifier
        self.functional = functional_

    @property
    def field_name(self) -> str:
        if len(self.field_names) != 1:
            raise ValueError("field_name is ambiguous for a mixed finite-element form.")
        return self.field_names[0]


def _action_domain(
    term: FiniteElementAction,
    discretization: AbstractPreparedLocalDiscretization,
    /,
) -> IntegrationDomain:
    from .fem._exterior_nitsche import ExteriorNitscheAction

    if term.domain is not None:
        domain = term.domain
    elif isinstance(term, ExteriorNitscheAction):
        if term.surface_quadrature is not None:
            domain = term.surface_quadrature.domain
        elif term.diffuse_plan is not None:
            domain = discretization.integration_domain("cell")
        else:
            domain = discretization.integration_domain("exterior_facet")
    elif isinstance(term, (BoundaryLoadAction, ExteriorFacetAction)):
        domain = discretization.integration_domain("exterior_facet")
    elif isinstance(term, InteriorFacetAction):
        domain = discretization.integration_domain("interior_facet")
    else:
        domain = discretization.integration_domain("cell")
    if domain.support_id != discretization.support.support_id:
        raise ValueError("Finite-element term domain belongs to another support.")
    return domain


def _action_rule(
    term: FiniteElementAction,
    block_name: str,
    cell_kind: str,
    /,
) -> ReferenceRule:
    rules = dict(term.rules)
    rule = rules[block_name] if block_name in rules else _default_rule(cell_kind)
    if isinstance(rule, EmbeddedQuadrature):
        return rule
    data = _reference_rule_data(rule)
    if data.cell != cell_kind:
        raise ValueError(
            f"Reference rule {data.cell!r} does not match cell kind {cell_kind!r}."
        )
    return rule


def finite_element_form_from_functional(
    functional: Functional,
    fields: Mapping[str, str],
    regions: Mapping[str, IntegrationDomain | None],
    /,
    *,
    rules: Mapping[
        str,
        Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]],
    ]
    | None = None,
    form_id: str | None = None,
) -> FiniteElementForm:
    """Bind one physical functional to finite-element local actions."""
    if not isinstance(functional, Functional):
        raise TypeError("functional must be a variational.Functional.")
    expected_fields = set(functional.field_names)
    if set(fields) != expected_fields:
        raise KeyError(
            "Finite-element functional fields must match exactly; "
            f"missing={tuple(sorted(expected_fields - set(fields)))}, "
            f"extra={tuple(sorted(set(fields) - expected_fields))}."
        )
    bound_fields = tuple(str(fields[name]) for name in functional.field_names)
    if any(not field for field in bound_fields):
        raise ValueError("Finite-element functional field bindings must be non-empty.")
    if len(set(bound_fields)) != len(bound_fields):
        raise ValueError("Finite-element functional field bindings must be one-to-one.")
    expected_regions = set(functional.region_names)
    if set(regions) != expected_regions:
        raise KeyError(
            "Finite-element functional regions must match exactly; "
            f"missing={tuple(sorted(expected_regions - set(regions)))}, "
            f"extra={tuple(sorted(set(regions) - expected_regions))}."
        )
    rule_bindings = {} if rules is None else dict(rules)
    unknown_rule_regions = tuple(sorted(set(rule_bindings).difference(expected_regions)))
    if unknown_rule_regions:
        raise KeyError(f"Unknown functional rule regions {unknown_rule_regions}.")
    field_mapping = {name: str(fields[name]) for name in functional.field_names}
    actions: list[LocalFunctionalAction] = []
    for term in functional.terms:
        term_semantic_fields = {spec.field_name for spec in term.fields}
        output_fields = tuple(
            field_mapping[name]
            for name in functional.variable_fields
            if name in term_semantic_fields
        )
        if not output_fields:
            raise ValueError(
                f"Functional term {term.identifier!r} has no active variable field."
            )
        actions.append(
            LocalFunctionalAction(
                term,
                field_mapping,
                output_fields,
                domain=regions[term.region],
                rules=rule_bindings.get(term.region, ()),
                action_id=f"{functional.identifier}:{term.identifier}",
            )
        )
    return FiniteElementForm(
        functional.identifier if form_id is None else form_id,
        bound_fields,
        actions,
        functional=functional,
    )


def _pure_neumann_sipg(form: FiniteElementForm, /) -> bool:
    facet_terms = tuple(
        term for term in form.actions if isinstance(term, SIPGFacetAction)
    )
    if not facet_terms:
        return False
    boundary_kinds = tuple(
        term.boundary.kind for term in facet_terms if term.boundary is not None
    )
    return not any(kind in ("dirichlet", "robin") for kind in boundary_kinds)


def _sipg_constant_subspace(
    form: FiniteElementForm,
    discretization: FiniteElementDiscretization,
    space: AbstractVectorSpace,
    /,
) -> LinearSubspace:
    if len(form.field_names) != 1:
        raise ValueError("SIPG nullspace construction requires one field.")
    field_index = discretization._field_index(form.field_names[0])
    dof_map = discretization.dof_maps[field_index]
    if dof_map.component_shape:
        raise ValueError("SIPG nullspace construction requires a scalar field.")
    cell_count = sum(block.cell_count for block in discretization.mesh.blocks)
    parents = np.arange(cell_count, dtype=np.int32)

    def root(value: int) -> int:
        current = int(value)
        while parents[current] != current:
            parents[current] = parents[parents[current]]
            current = int(parents[current])
        return current

    def union(first: int, second: int) -> None:
        first_root = root(first)
        second_root = root(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for owner, neighbor in zip(
        np.asarray(discretization.interior_facet_domain.owner_cells),
        np.asarray(discretization.interior_facet_domain.neighbor_cells),
        strict=True,
    ):
        union(int(owner), int(neighbor))
    roots = tuple(sorted({root(cell) for cell in range(cell_count)}))
    component_by_root = {value: index for index, value in enumerate(roots)}
    dtype = np.asarray(space.zeros()).dtype
    basis = np.zeros((space.size, len(roots)), dtype=dtype)
    cell_offset = 0
    for block_dofs in dof_map.cell_dofs:
        routes = np.asarray(block_dofs, dtype=np.int32)
        for local_cell, dofs in enumerate(routes):
            component = component_by_root[root(cell_offset + local_cell)]
            basis[dofs, component] = 1.0
        cell_offset += routes.shape[0]
    return LinearSubspace(
        space,
        basis,
        subspace_id=canonical_fingerprint(
            {
                "kind": "sipg-constant-nullspace",
                "topology": discretization.mesh.topology_id,
                "field": form.field_names[0],
                "components": len(roots),
            }
        ),
    )


def _rule_coefficient_values(
    coefficient: VariationalCoefficient,
    discretization: FiniteElementDiscretization,
    context: FiniteElementExecutionContext,
    block_index: int,
    rule: ReferenceRule,
    rule_data: ReferenceCellData,
    physical_points: Array,
    entity_indices: np.ndarray,
    /,
) -> Array:
    """Coefficient values at one block's cell-rule points, broadcast over them."""
    coefficient_dofs = None
    coefficient_basis = None
    coefficient_orientations = None
    coefficient_field_space_id = coefficient.field_space_id
    if coefficient.location == "dof":
        coefficient_fields = tuple(
            index
            for index, space in enumerate(discretization.field_spaces)
            if space.field_space_id == coefficient_field_space_id
        )
        if len(coefficient_fields) != 1:
            raise ValueError(
                "Tensor-diffusion DOF coefficient field is not uniquely available."
            )
        coefficient_field_index = coefficient_fields[0]
        coefficient_dofs = discretization.dof_maps[coefficient_field_index].cell_dofs[
            block_index
        ]
        coefficient_basis = discretization.elements[coefficient_field_index][
            block_index
        ].tabulate(rule_data.points)[0]
        coefficient_orientations = discretization.dof_maps[
            coefficient_field_index
        ].orientations[block_index]
    values = coefficient.evaluate(
        physical_points,
        context,
        entity_indices=entity_indices,
        dof_indices=coefficient_dofs,
        dof_orientations=coefficient_orientations,
        basis_values=coefficient_basis,
        support_id=(
            discretization.support.support_id
            if coefficient.support_id is not None
            else None
        ),
        entity_set_id=(
            discretization.cell_domain.entity_set_id
            if coefficient.entity_set_id is not None
            else None
        ),
        field_space_id=coefficient_field_space_id,
        rule_id=(_rule_id(rule) if coefficient.rule_id is not None else None),
    )
    point_shape = physical_points.shape[:-1]
    dimension = physical_points.shape[-1]
    if values.shape == ():
        return jnp.broadcast_to(values, point_shape)
    if values.shape == (dimension, dimension):
        return jnp.broadcast_to(values, point_shape + (dimension, dimension))
    return values


def _assemble_cell_action(
    action: TensorDiffusionAction | CellResidualAction,
    discretization: FiniteElementDiscretization,
    context: FiniteElementExecutionContext,
    local_tensor: Callable[
        [int, ReferenceRule, ReferenceCellData, FiniteElementBlockGeometry, np.ndarray],
        Array,
    ],
    /,
    *,
    kind: str,
    coefficient_id: str | None,
    properties: OperatorProperties,
    coupled_components: bool,
) -> SparseLinearMap:
    """Assemble one cell action's per-block local tensors on its domain and rules."""
    domain = _action_domain(action, discretization)
    active_cells = np.asarray(domain.entity_indices, dtype=np.int32)
    local_values = []
    cell_start = 0
    for block_index, block in enumerate(discretization.mesh.blocks):
        rule = _action_rule(action, block.name, block.cell_kind)
        rule_data = _reference_rule_data(rule)
        geometry = discretization.evaluate_block_geometry(
            action.field_name,
            block_index,
            _finite_element_runtime(context).coordinates,
            rule_data.points,
            rule_data.weights,
        )
        entity_indices = np.arange(
            cell_start, cell_start + block.cell_count, dtype=np.int32
        )
        local = local_tensor(block_index, rule, rule_data, geometry, entity_indices)
        active = np.isin(entity_indices, active_cells)
        local_values.append(jnp.where(active[:, None, None], local, 0.0))
        cell_start += block.cell_count
    return discretization.assemble_cell_operator(
        action.field_name,
        tuple(local_values),
        operator_id=canonical_fingerprint(
            {
                "kind": kind,
                "action": action.action_id,
                "coefficient": coefficient_id,
                "runtime": _runtime_id(context),
                "domain": domain.domain_id,
            }
        ),
        properties=properties,
        coupled_components=coupled_components,
    )


def _assemble_tensor_diffusion_action(
    action: TensorDiffusionAction,
    discretization: FiniteElementDiscretization,
    context: FiniteElementExecutionContext,
    /,
) -> SparseLinearMap:
    field_index = discretization._field_index(action.field_name)
    if discretization.dof_maps[field_index].component_shape:
        raise ValueError("TensorDiffusionAction requires a scalar finite-element field.")

    def local_tensor(
        block_index: int,
        rule: ReferenceRule,
        rule_data: ReferenceCellData,
        geometry: FiniteElementBlockGeometry,
        entity_indices: np.ndarray,
    ) -> Array:
        coefficient_values = _rule_coefficient_values(
            action.diffusivity,
            discretization,
            context,
            block_index,
            rule,
            rule_data,
            geometry.physical_points,
            entity_indices,
        )
        point_shape = geometry.physical_points.shape[:-1]
        dimension = geometry.physical_points.shape[-1]
        tensor = action.physical_tensor(
            coefficient_values,
            dimension,
            leading_shape=point_shape,
        )
        return ein.contract(
            "cq,cqid,cqde,cqje->cij",
            geometry.physical_weights,
            geometry.physical_gradients,
            tensor,
            geometry.physical_gradients,
        )

    return _assemble_cell_action(
        action,
        discretization,
        context,
        local_tensor,
        kind="finite-element-tensor-diffusion",
        coefficient_id=action.diffusivity.coefficient_id,
        properties=action.properties,
        coupled_components=False,
    )


def _is_structural_elasticity(
    action: FiniteElementAction, /
) -> TypeGuard[CellResidualAction]:
    """Whether ``action`` is a single-field `LinearElasticityKernel` residual."""
    return (
        isinstance(action, CellResidualAction)
        and isinstance(action.kernel, LinearElasticityKernel)
        and action.input_fields == (action.field_name,)
    )


def _assemble_linear_elasticity_action(
    action: CellResidualAction,
    discretization: FiniteElementDiscretization,
    context: FiniteElementExecutionContext,
    /,
) -> SparseLinearMap:
    """Coupled vector stiffness ``K[(i, a), (j, b)]`` of the elasticity residual.

    Local blocks are node-major ``(node, component)``, the global DOF order
    ``dof * d + component`` of vector finite-element fields.
    """
    kernel = action.kernel
    if not isinstance(kernel, LinearElasticityKernel):
        raise TypeError("Structural elasticity requires a LinearElasticityKernel.")
    field_index = discretization._field_index(action.field_name)
    dimension = discretization.mesh.ambient_dimension
    if discretization.dof_maps[field_index].component_shape != (dimension,):
        raise ValueError(
            "Linear elasticity requires a vector field with one component per "
            "physical coordinate."
        )
    domain = _action_domain(action, discretization)
    active_cells = np.asarray(domain.entity_indices, dtype=np.int32)
    use_b_bar = kernel.stabilization is not None and kernel.stabilization.kind == "b_bar"

    def local_tensor(
        block_index: int,
        rule: ReferenceRule,
        rule_data: ReferenceCellData,
        geometry: FiniteElementBlockGeometry,
        entity_indices: np.ndarray,
    ) -> Array:
        gradients = geometry.physical_gradients
        weights = geometry.physical_weights
        point_shape = (weights.shape[0], weights.shape[1])
        lam_raw = _rule_coefficient_values(
            kernel.lame_lambda,
            discretization,
            context,
            block_index,
            rule,
            rule_data,
            geometry.physical_points,
            entity_indices,
        )
        mu_raw = _rule_coefficient_values(
            kernel.shear_modulus,
            discretization,
            context,
            block_index,
            rule,
            rule_data,
            geometry.physical_points,
            entity_indices,
        )
        lam_q = _broadcast_elasticity_modulus(
            lam_raw, point_shape, gradients.dtype, "lame_lambda"
        )
        mu_q = _broadcast_elasticity_modulus(
            mu_raw, point_shape, gradients.dtype, "shear_modulus"
        )
        active = jnp.asarray(np.isin(entity_indices, active_cells), dtype=jnp.bool_)
        lam_q, mu_q = _validate_elasticity_moduli(
            lam_q, mu_q, dimension, valid=active[:, None]
        )
        one = jnp.asarray(1.0, dtype=gradients.dtype)
        lam_q = jnp.where(active[:, None], lam_q, one)
        mu_q = jnp.where(active[:, None], mu_q, one)
        if use_b_bar:
            from .fem._volumetric import (
                b_bar_elasticity_cell_stiffness,
                cell_averaged_basis_gradients,
            )

            avg_gradients = cell_averaged_basis_gradients(gradients, weights)
            return b_bar_elasticity_cell_stiffness(
                lam_q, mu_q, weights, gradients, avg_gradients
            )
        return _hooke_cell_stiffness(lam_q, mu_q, weights, gradients)

    return _assemble_cell_action(
        action,
        discretization,
        context,
        local_tensor,
        kind="finite-element-linear-elasticity",
        coefficient_id=kernel.kernel_id,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        ),
        coupled_components=True,
    )


_STRUCTURAL_SPARSE_LEAVES = (
    AbstractSparseLinearOperator,
    IdentityLinearOperator,
    DiagonalLinearOperator,
    PermutationLinearOperator,
    TriangularLinearOperator,
    TridiagonalLinearOperator,
    BandedLinearOperator,
    LocalBlockDiagonalLinearOperator,
)


def _is_structurally_sparse_operator(operator: AbstractLinearOperator, /) -> bool:
    """Whether ``operator`` lowers to sparse storage without dense materialization."""
    if operator.batch_shape:
        return False
    if isinstance(operator, _STRUCTURAL_SPARSE_LEAVES):
        return True
    if isinstance(
        operator,
        (
            ScaledLinearOperator,
            TwoSidedScaledLinearOperator,
            TransposeLinearOperator,
        ),
    ):
        return _is_structurally_sparse_operator(operator.operator)
    if isinstance(operator, (SumLinearOperator, ComposedLinearOperator)):
        return _is_structurally_sparse_operator(
            operator.left
        ) and _is_structurally_sparse_operator(operator.right)
    if isinstance(operator, (KroneckerLinearOperator, KroneckerSumLinearOperator)):
        return all(
            _is_structurally_sparse_operator(factor) for factor in operator.factors
        )
    if isinstance(operator, BlockLinearOperator):
        return all(
            _is_structurally_sparse_operator(block)
            for row in operator.blocks
            for block in row
            if block is not None
        )
    if isinstance(operator, BlockDiagonalLinearOperator):
        return all(_is_structurally_sparse_operator(block) for block in operator.blocks)
    return False


def _action_supports_sparse_tangent(
    action: FiniteElementAction,
    discretization: FiniteElementDiscretization,
    /,
) -> bool:
    from .fem._exterior_nitsche import (
        ExteriorNitscheAction,
        GhostPenaltyFacetAction,
    )

    if isinstance(action, MassAction):
        field_index = discretization._field_index(action.field_name)
        return all(
            not element.value_shape for element in discretization.elements[field_index]
        )
    if isinstance(action, LocalFunctionalAction):
        return _action_domain(action, discretization).kind == "cell"
    if isinstance(action, CellResidualAction) and isinstance(
        action.kernel, LinearElasticityKernel
    ):
        return action.input_fields == (action.field_name,)
    return isinstance(
        action,
        (
            SourceAction,
            BoundaryLoadAction,
            DiffusionAction,
            TensorDiffusionAction,
            CellBilinearAction,
            CellEnergyAction,
            CellResidualAction,
            ExteriorNitscheAction,
            GhostPenaltyFacetAction,
        ),
    )


def _is_affine_tangent_action(action: FiniteElementAction, /) -> bool:
    from .fem._exterior_nitsche import (
        _DiffusionNitscheFlux,
        _LinearElasticityNitscheFlux,
        ExteriorNitscheAction,
        GhostPenaltyFacetAction,
    )

    if isinstance(action, ExteriorNitscheAction):
        return isinstance(
            action.flux_evaluator,
            (_DiffusionNitscheFlux, _LinearElasticityNitscheFlux),
        )
    return isinstance(
        action,
        (
            DiffusionAction,
            TensorDiffusionAction,
            MassAction,
            SourceAction,
            BoundaryLoadAction,
            CellBilinearAction,
            GhostPenaltyFacetAction,
        ),
    ) or _is_structural_elasticity(action)


def _merged_properties(
    declared: OperatorProperties, structural: OperatorProperties, /
) -> OperatorProperties:
    """Union of declared and structural claims, keeping the stronger evidence."""
    names = (
        "diagonal",
        "triangular",
        "self_adjoint",
        "positive_definite",
        "positive_semidefinite",
        "block_diagonal",
    )
    claims = {
        name: True
        for name in names
        if getattr(declared, name) or getattr(structural, name)
    }
    evidence = {}
    for name in claims:
        for source in (declared, structural):
            if source.certifies(name):
                evidence[name] = source.evidence_for(name)
                break
    return OperatorProperties(
        **claims,
        rank=declared.rank if declared.rank is not None else structural.rank,
        evidence=evidence,
    )


def _dirichlet_rows(
    constraint: AbstractDiscreteDirichletConstraint, layout: DofLayout, /
) -> Array:
    """Coefficient rows with at least one constrained component.

    Rows are C-order flat indices of the field's row axes (the tensor axes of
    a tensor DOF layout, otherwise the leading axis), the index space of
    side-trace support rows; the remaining axes are components.
    """
    full_space = constraint.constraint_map.full_space
    if not isinstance(full_space, ArraySpace):
        raise TypeError("Discrete Dirichlet constraints act on array field spaces.")
    row_axes = len(layout.axis_shape) if isinstance(layout, TensorDofLayout) else 1
    width = prod(full_space.shape[row_axes:])
    rows = np.unique(np.asarray(constraint.constrained_dofs) // width)
    return jnp.asarray(rows.astype(np.int32))


def _sipg_boundary_kind(boundary: SIPGBoundaryCondition, /) -> ImpositionKind:
    match boundary.kind:
        case "dirichlet":
            return "weak"
        case "neumann":
            return "natural"
        case "robin":
            return "robin"
        case _:
            assert_never(boundary.kind)


def _boundary_imposition_kind(action: FiniteElementAction, /) -> ImpositionKind | None:
    """Classify how one form action imposes a boundary law (None: no boundary law)."""
    from .fem._exterior_nitsche import ExteriorNitscheAction, GhostPenaltyFacetAction

    match action:
        case BoundaryLoadAction():
            return "natural"
        case ExteriorFacetAction() | ExteriorNitscheAction():
            return "weak"
        case SIPGFacetAction():
            return (
                None if action.boundary is None else _sipg_boundary_kind(action.boundary)
            )
        case LocalFunctionalAction():
            exterior = (
                action.domain is not None and action.domain.kind == "exterior_facet"
            )
            return "weak" if exterior else None
        case (
            DiffusionAction()
            | TensorDiffusionAction()
            | MassAction()
            | SourceAction()
            | CellResidualAction()
            | PairwiseVolumeFluxAction()
            | InteriorFacetAction()
            | GhostPenaltyFacetAction()
            | CellEnergyAction()
            | CellBilinearAction()
            | PreparedOperatorAction()
        ):
            return None
        case _:
            assert_never(action)


def _facet_subdomain(
    discretization: AbstractPreparedLocalDiscretization, kind: str, facets: np.ndarray, /
) -> IntegrationDomain:
    """The exterior- or interior-facet domain restricted to `facets` in their order."""
    match kind:
        case "exterior_facet" | "interior_facet":
            base = discretization.integration_domain(kind)
        case _:
            raise ValueError("Side actions act on exterior or interior facets.")
    base_facets = np.asarray(base.entity_indices)
    rows = np.minimum(np.searchsorted(base_facets, facets), base_facets.size - 1)
    if base_facets.size == 0 or not np.array_equal(base_facets[rows], facets):
        raise ValueError(f"The trace facets are not {kind} facets of this problem.")
    return IntegrationDomain(
        kind,
        facets,
        base.support_id,
        base.entity_set_id,
        owner_cells=np.asarray(base.owner_cells)[rows],
        neighbor_cells=np.asarray(base.neighbor_cells)[rows],
        owner_local_entities=np.asarray(base.owner_local_entities)[rows],
        neighbor_local_entities=np.asarray(base.neighbor_local_entities)[rows],
        selection_id=base.selection_id,
    )


def _prepare_field_constraints(
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    constraint: ConstraintMap
    | AbstractDiscreteDirichletConstraint
    | FiniteElementLinearConstraint
    | None,
    dirichlet_values: ArrayLike | Callable[[Array], ArrayLike] | None,
    constraints: Mapping[
        str,
        ConstraintMap
        | AbstractDiscreteDirichletConstraint
        | FiniteElementLinearConstraint,
    ]
    | None,
    dirichlet_values_by_field: Mapping[str, ArrayLike | Callable[[Array], ArrayLike]]
    | None,
    /,
) -> tuple[tuple[ConstraintMap | None, ...], object, tuple[Array | None, ...]]:
    """Bind declared fields to their admissible affine constraint and lift."""
    if len(form.field_names) > 1 and (
        constraint is not None or dirichlet_values is not None
    ):
        raise ValueError(
            "Mixed forms require field-keyed constraints and Dirichlet values."
        )
    resolved_constraints = {} if constraints is None else dict(constraints)
    resolved_values = (
        {} if dirichlet_values_by_field is None else dict(dirichlet_values_by_field)
    )
    if len(form.field_names) == 1:
        field_name = form.field_names[0]
        if constraint is not None:
            resolved_constraints[field_name] = constraint
        if dirichlet_values is not None:
            resolved_values[field_name] = dirichlet_values
    unknown_constraints = set(resolved_constraints) - set(form.field_names)
    unknown_values = set(resolved_values) - set(form.field_names)
    if unknown_constraints or unknown_values:
        raise ValueError("Constraint/value mappings contain unknown fields.")
    if resolved_constraints and any(
        isinstance(term, SIPGFacetAction) for term in form.actions
    ):
        raise ValueError(
            "DG SIPG Dirichlet data must use Nitsche boundary terms, not strong finite-element constraints."
        )
    constraint_values = []
    dirichlet_rows: list[Array | None] = []
    lifts = []
    for field_name in form.field_names:
        field_index = discretization._field_index(field_name)
        full_space = discretization.field_spaces[field_index].vector_space
        constraint_value = resolved_constraints.get(field_name)
        boundary_values = resolved_values.get(field_name)
        if constraint_value is None:
            if boundary_values is not None:
                raise ValueError(
                    f"Dirichlet values for {field_name!r} require a constraint."
                )
            lift_value = full_space.zeros()
        else:
            if isinstance(constraint_value, ConstraintMap):
                if boundary_values is not None:
                    raise ValueError(
                        "Plain ConstraintMap values are homogeneous and do not accept Dirichlet values."
                    )
                constraint_map = constraint_value
                lift_value = full_space.zeros()
            elif isinstance(
                constraint_value,
                (
                    AbstractDiscreteDirichletConstraint,
                    FiniteElementLinearConstraint,
                ),
            ):
                if constraint_value.field_name != field_name:
                    raise ValueError("Constraint field does not match its map key.")
                constraint_map = constraint_value.constraint_map
                if isinstance(constraint_value, FiniteElementLinearConstraint):
                    if boundary_values is not None:
                        raise ValueError(
                            "Homogeneous hp constraints do not accept Dirichlet values."
                        )
                    lift_value = constraint_value.lift()
                else:
                    if boundary_values is None:
                        raise ValueError(
                            f"Constraint for {field_name!r} requires Dirichlet values."
                        )
                    lift_value = constraint_value.lift(boundary_values)
            else:
                raise TypeError(
                    "constraints must contain ConstraintMap or finite-element constraint values."
                )
            if not constraint_map.full_space.compatible(full_space):
                raise ValueError(
                    "Constraint full space does not match its declared field."
                )
        constraint_values.append(None if constraint_value is None else constraint_map)
        lifts.append(lift_value)
        dirichlet_rows.append(
            _dirichlet_rows(
                constraint_value, discretization.field_spaces[field_index].layout
            )
            if isinstance(constraint_value, AbstractDiscreteDirichletConstraint)
            else None
        )
    constraints_ = tuple(constraint_values)
    lift = lifts[0] if len(lifts) == 1 else tuple(lifts)
    return constraints_, lift, tuple(dirichlet_rows)


class CompiledFiniteElementProblem(StrictModule, NonTrainableState):
    form: FiniteElementForm
    discretization: AbstractPreparedLocalDiscretization
    constraint: ConstraintMap | None
    constraints: tuple[ConstraintMap | None, ...]
    execution_policy: FiniteElementExecutionPolicy
    _action_ir: LocalActionIR
    _workset_program: WorksetProgram
    _kernel_table: KernelTable
    lift: object
    dirichlet_rows: tuple[Array | None, ...]
    discretization_bundle: DiscretizationBundle
    compilation_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        form: FiniteElementForm,
        discretization: AbstractPreparedLocalDiscretization,
        /,
        *,
        constraint: ConstraintMap
        | AbstractDiscreteDirichletConstraint
        | FiniteElementLinearConstraint
        | None = None,
        dirichlet_values: ArrayLike | Callable[[Array], ArrayLike] | None = None,
        constraints: Mapping[
            str,
            ConstraintMap
            | AbstractDiscreteDirichletConstraint
            | FiniteElementLinearConstraint,
        ]
        | None = None,
        dirichlet_values_by_field: Mapping[str, ArrayLike | Callable[[Array], ArrayLike]]
        | None = None,
        execution_policy: FiniteElementExecutionPolicy | None = None,
    ) -> None:
        policy = (
            (
                FiniteElementExecutionPolicy()
                if isinstance(discretization, FiniteElementDiscretization)
                else FiniteElementExecutionPolicy(
                    realization="matrix_free",
                    local_kernel="auto",
                )
            )
            if execution_policy is None
            else execution_policy
        )
        if not isinstance(policy, FiniteElementExecutionPolicy):
            raise TypeError(
                "execution_policy must be FiniteElementExecutionPolicy or None."
            )
        if not isinstance(discretization, FiniteElementDiscretization):
            from .fem._exterior_nitsche import (
                ExteriorNitscheAction,
                GhostPenaltyFacetAction,
            )

            if any(
                isinstance(
                    action,
                    (
                        ExteriorFacetAction,
                        ExteriorNitscheAction,
                        GhostPenaltyFacetAction,
                        InteriorFacetAction,
                        SIPGFacetAction,
                    ),
                )
                for action in form.actions
            ):
                raise ValueError("Non-load facet actions remain finite-element-gated.")
        constraints_, lift, dirichlet_rows = _prepare_field_constraints(
            form,
            discretization,
            constraint,
            dirichlet_values,
            constraints,
            dirichlet_values_by_field,
        )
        from .fem import (
            compile_workset_program,
            kernel_table_from_form,
            lower_finite_element_form,
        )

        action_ir = lower_finite_element_form(form, discretization)
        workset_program = compile_workset_program(
            action_ir,
            form,
            discretization,
            local_kernel=policy.local_kernel,
            realization=policy.realization,
        )
        kernel_table = kernel_table_from_form(
            form,
            action_ir,
            workset_program,
            discretization,
            local_kernel=policy.local_kernel,
            realization=policy.realization,
        )
        compilation_id = canonical_fingerprint(
            {
                "kind": "compiled-finite-element-problem",
                "form": form.form_id,
                "terms": [_action_payload(term) for term in form.actions],
                "discretization": discretization.prepared_id,
                "precision": discretization.precision_policy.policy_id,
                "constraints": [
                    None if value is None else value.constraint_id
                    for value in constraints_
                ],
                "lift": array_tree_fingerprint(lift),
                "kernel_table": kernel_table.table_id,
                "action_ir": action_ir.ir_id,
                "workset_program": workset_program.program_id,
                "execution_policy": policy.policy_id,
            }
        )
        form_key = DiscretizationKey(
            "finite_element_form",
            DiscretizationRole.RESIDUAL,
            domain_labels=discretization.key.domain_labels,
        )
        self.form = form
        self.discretization = discretization
        self.constraint = constraints_[0] if len(constraints_) == 1 else None
        self.constraints = constraints_
        self.execution_policy = policy
        self._action_ir = action_ir
        self._workset_program = workset_program
        self._kernel_table = kernel_table
        self.lift = lift
        self.dirichlet_rows = dirichlet_rows
        self.discretization_bundle = DiscretizationBundle(
            (
                DiscretizationRecord(
                    discretization.key,
                    type(discretization).__name__,
                    discretization.prepared_id,
                    numeric_version=discretization.numeric_version,
                    precision_evidence_id=discretization.precision_evidence_id,
                    resource_evidence_id=discretization.resource_evidence_id,
                ),
                DiscretizationRecord(
                    form_key,
                    "compiled-finite-element-form",
                    compilation_id,
                    dependency_key_ids=(discretization.key.key_id,),
                ),
            )
        )
        self.compilation_id = compilation_id

    @property
    def field_index(self) -> int:
        if len(self.form.field_names) != 1:
            raise ValueError("field_index is ambiguous for a mixed form.")
        return self.discretization._field_index(self.form.field_names[0])

    @property
    def full_space(self) -> AbstractVectorSpace:
        spaces = tuple(
            self.discretization.field_spaces[
                self.discretization._field_index(name)
            ].vector_space
            for name in self.form.field_names
        )
        return (
            spaces[0]
            if len(spaces) == 1
            else BlockSpace(spaces, names=self.form.field_names)
        )

    @property
    def state_space(self) -> AbstractVectorSpace:
        spaces = tuple(
            (
                self.discretization.field_spaces[
                    self.discretization._field_index(name)
                ].vector_space
                if constraint is None
                else constraint.reduced_space
            )
            for name, constraint in zip(
                self.form.field_names,
                self.constraints,
                strict=True,
            )
        )
        return (
            spaces[0]
            if len(spaces) == 1
            else BlockSpace(spaces, names=self.form.field_names)
        )

    @property
    def residual_space(self) -> AbstractVectorSpace:
        if len(self.form.field_names) == 1:
            return DualSpace(self.state_space)
        state_space = self.state_space
        # Mixed forms always build product spaces.
        if not (isinstance(state_space, BlockSpace)):
            raise RuntimeError(
                "Internal invariant failed: isinstance(state_space, BlockSpace)."
            )
        return BlockSpace(
            tuple(DualSpace(space) for space in state_space.spaces),
            names=self.form.field_names,
        )

    @property
    def constraint_map(self) -> ConstraintMap | None:
        if len(self.form.field_names) == 1:
            constraint = self.constraints[0]
            return constraint
        full_space = self.full_space
        state_space = self.state_space
        # Mixed forms always build product spaces.
        if not (
            isinstance(full_space, BlockSpace) and isinstance(state_space, BlockSpace)
        ):
            raise RuntimeError(
                "Internal invariant failed: isinstance(full_space, BlockSpace) and isinstance(state_space, BlockSpace)."
            )
        blocks = []
        for row, (full_block, reduced_block, constraint) in enumerate(
            zip(
                full_space.spaces,
                state_space.spaces,
                self.constraints,
                strict=True,
            )
        ):
            block_row = []
            for column in range(len(self.form.field_names)):
                if row != column:
                    block_row.append(None)
                elif constraint is None:
                    block_row.append(IdentityLinearOperator(full_block))
                else:
                    block_row.append(constraint.prolongation)
            blocks.append(tuple(block_row))
        prolongation = BlockLinearOperator(
            tuple(blocks),
            source=state_space,
            target=full_space,
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-block-constraint-prolongation",
                    "compilation": self.compilation_id,
                }
            ),
        )
        return ConstraintMap(
            self.full_space,
            self.state_space,
            prolongation,
            constraint_id=canonical_fingerprint(
                {
                    "kind": "finite-element-block-constraint-map",
                    "compilation": self.compilation_id,
                }
            ),
        )

    def _execution_context(
        self,
        args: object,
        /,
    ) -> FiniteElementExecutionContext:
        if isinstance(args, FiniteElementExecutionContext):
            context = args
        else:
            context = FiniteElementExecutionContext(
                self.discretization.default_runtime,
                lift=self.lift,
                user_args=args,
            )
        self.discretization.validate_local_runtime(context.runtime)
        return context

    def expand(self, state: object, args: object = None, /) -> PyTree[Array]:
        values = self.state_space.validate(state)
        context = self._execution_context(args)
        lifts = self.lift if context.lift is None else context.lift
        if len(self.form.field_names) == 1:
            constraint = self.constraints[0]
            if constraint is None:
                return self.full_space.validate(values)
            return constraint.expand(values, lifts)
        if not isinstance(lifts, tuple):
            raise ValueError("Mixed finite-element lifts must be field-block tuples.")
        full_space = self.full_space
        # Mixed forms always build product spaces.
        if not (isinstance(full_space, BlockSpace)):
            raise RuntimeError(
                "Internal invariant failed: isinstance(full_space, BlockSpace)."
            )
        expanded = []
        for value, lift, constraint, full_block in zip(
            values,
            lifts,
            self.constraints,
            full_space.spaces,
            strict=True,
        ):
            expanded.append(
                full_block.validate(value)
                if constraint is None
                else constraint.expand(value, lift)
            )
        return self.full_space.validate(tuple(expanded))

    @property
    def potential_compatible(self) -> bool:
        """Whether the residual is generated from one declared scalar functional."""
        return (
            self.form.functional is not None
            and bool(self.form.actions)
            and all(
                isinstance(action, LocalFunctionalAction) for action in self.form.actions
            )
        )

    def _full_potential_evaluation(
        self,
        state: object,
        args: object = None,
        /,
    ) -> FunctionalEvaluation:
        from .fem._executor import execute_finite_element_potential

        if not self.potential_compatible or self.form.functional is None:
            raise ValueError(
                "Finite-element potential evaluation requires a form generated "
                "from variational.Functional; arbitrary residual, flux, source, "
                "and operator actions are not relabeled as conservative."
            )
        full = self.full_space.validate(state)
        context = self._execution_context(args)
        value, term_values = execute_finite_element_potential(
            self._workset_program,
            self.form,
            self.discretization,
            full,
            context,
        )
        return FunctionalEvaluation(
            value,
            term_values,
            functional_id=self.form.functional.functional_id,
            binding_id=self.form.form_id,
        )

    def full_potential(self, state: object, args: object = None, /) -> Array:
        """Evaluate the declared scalar functional on the full state space."""
        return self._full_potential_evaluation(state, args).value

    def potential_evaluation(
        self,
        state: object,
        args: object = None,
        /,
    ) -> FunctionalEvaluation:
        """Evaluate ordered functional terms on the constrained state space."""
        context = self._execution_context(args)
        return self._full_potential_evaluation(self.expand(state, context), context)

    def potential(self, state: object, args: object = None, /) -> Array:
        """Evaluate the scalar functional on the constrained state space."""
        return self.potential_evaluation(state, args).value

    def value_and_residual(
        self, state: object, args: object = None, /
    ) -> tuple[Array, PyTree[Array]]:
        """Return the scalar functional and reduced variation in one local pass."""
        from .fem._executor import execute_finite_element_value_and_residual

        state_ = self.state_space.validate(state)
        context = self._execution_context(args)
        full = self.expand(state_, context)
        value, _term_values, full_residual = execute_finite_element_value_and_residual(
            self._workset_program,
            self.form,
            self.discretization,
            full,
            self.execution_policy.accumulation,
            context,
        )
        if len(self.form.field_names) == 1:
            constraint = self.constraints[0]
            reduced = (
                self.residual_space.validate(full_residual)
                if constraint is None
                else constraint.pullback_dual(full_residual)
            )
        else:
            reduced = self.residual_space.validate(
                tuple(
                    block if constraint is None else constraint.pullback_dual(block)
                    for block, constraint in zip(
                        full_residual,
                        self.constraints,
                        strict=True,
                    )
                )
            )
        return value, reduced

    def as_minimization_problem(self) -> MinimizationProblem:
        """Expose the declared scalar functional to iterative optimization."""
        if not self.potential_compatible:
            raise ValueError("Only functional-generated forms define minimization.")
        return MinimizationProblem(lambda state, args: self.potential(state, args))

    def full_residual(self, state: object, args: object = None, /) -> PyTree[Array]:
        """Weak residual on the full space, one compiled program per problem."""
        return run_owned_program(
            self,
            "full-residual",
            CompiledFiniteElementProblem._full_residual,
            state,
            args,
        )

    def _full_residual(self, state: object, args: object, /) -> PyTree[Array]:
        from .fem._executor import execute_finite_element_residual

        full = self.full_space.validate(state)
        context = self._execution_context(args)
        return execute_finite_element_residual(
            self._action_ir,
            self._workset_program,
            self.form,
            self._kernel_table,
            self.discretization,
            full,
            self.execution_policy.accumulation,
            context,
        )

    def residual(self, state: object, args: object = None, /) -> PyTree[Array]:
        """Reduced weak residual, one compiled program per problem.

        Executed op by op, the quadrature workset keeps every unfused
        intermediate of the cell metric and kernels resident, and each
        control-flow primitive compiles a fresh executable per call.
        """
        return run_owned_program(
            self, "residual", CompiledFiniteElementProblem._residual, state, args
        )

    def _residual(self, state: object, args: object, /) -> PyTree[Array]:
        context = self._execution_context(args)
        full_residual = self._full_residual(self.expand(state, context), context)
        if len(self.form.field_names) == 1:
            constraint = self.constraints[0]
            if constraint is None:
                return self.residual_space.validate(full_residual)
            return constraint.pullback_dual(full_residual)
        reduced = tuple(
            full if constraint is None else constraint.pullback_dual(full)
            for full, constraint in zip(
                full_residual,
                self.constraints,
                strict=True,
            )
        )
        return self.residual_space.validate(reduced)

    def weak_residual(self, state: object, args: object = None, /) -> PyTree[Array]:
        """Return the assembled dual-valued weak residual without a mass inverse."""
        return self.residual(state, args)

    def boundary_impositions(self) -> tuple[BoundaryImposition, ...]:
        """Report the provenance of every boundary law this problem imposes.

        Strong rows come from discrete Dirichlet constraints (a row is reported
        when any of its components is constrained). Boundary loads and SIPG
        Neumann data are natural, SIPG Robin data are Robin terms, and SIPG
        Dirichlet (Nitsche) terms, exterior-facet residual actions, and
        exterior-facet functional terms are weak impositions acting through the
        field's own trace. Plain `ConstraintMap` values and homogeneous
        periodic/hanging-node constraints restrict the space and are not
        boundary laws, so they are not reported. The order is canonical:
        form field order, then imposition kind, then source.
        """
        kinds = get_args(ImpositionKind)
        impositions = [
            (position, kind, source, imposition)
            for position, field_name in enumerate(self.form.field_names)
            for kind, source, imposition in self._field_impositions(field_name)
        ]
        impositions.sort(key=lambda item: (item[0], kinds.index(item[1]), item[2]))
        return tuple(item[3] for item in impositions)

    def _field_space_id(self, field_name: str, /) -> str:
        index = self.discretization._field_index(field_name)
        return self.discretization.field_spaces[index].field_space_id

    def _field_impositions(
        self, field_name: str, /
    ) -> list[tuple[ImpositionKind, str, BoundaryImposition]]:
        """Strong and facet impositions acting on one field of the form."""
        space_id = self._field_space_id(field_name)
        position = self.form.field_names.index(field_name)
        rows = self.dirichlet_rows[position]
        constraint = self.constraints[position]
        result: list[tuple[ImpositionKind, str, BoundaryImposition]] = []
        if rows is not None and constraint is not None:
            result.append(
                (
                    "strong",
                    constraint.constraint_id,
                    BoundaryImposition(
                        "strong",
                        field_space_id=space_id,
                        source_id=constraint.constraint_id,
                        rows=np.asarray(rows),
                    ),
                )
            )
        for action in self.form.actions:
            kind = _boundary_imposition_kind(action)
            if kind is None or field_name not in _action_output_fields(action):
                continue
            domain = _action_domain(action, self.discretization)
            result.append(
                (
                    kind,
                    action.action_id,
                    BoundaryImposition(
                        kind,
                        field_space_id=space_id,
                        source_id=action.action_id,
                        entity_set_id=domain.entity_set_id,
                        facets=np.asarray(domain.entity_indices),
                    ),
                )
            )
        return result

    def prepare_conormal_flux(self, trace: PreparedTraceAction, /) -> PreparedFluxAction:
        """Publish the residual-reaction conormal flux on the rows of one trace.

        The flux evaluates the full weak residual of this problem's physical
        operator on `trace.support_rows` of the traced field (the field block
        of a mixed form). At a state satisfying the remaining rows this is the
        outward conormal flux tested against the facet basis functions,
        including every facet of their support. The trace must be an exterior
        facet trace of an H1 field of this problem's local discretization (finite
        elements, explicit polygons, or isogeometric patches).
        """
        field_position = self._traced_field_position(trace)
        descriptor = trace.descriptor
        discretization = self.discretization
        field_index = discretization._field_index(self.form.field_names[field_position])
        if descriptor.domain_kind != "exterior_facet":
            raise ValueError(
                "Residual reactions are published on exterior facets; interior "
                "facets carry two-sided fluxes that no single row set represents."
            )
        match discretization:
            case FiniteElementDiscretization():
                h1 = all(
                    element.continuity == "conforming"
                    and element.value_spec.form_type.degree == 0
                    for element in discretization.elements[field_index]
                )
            case _:
                h1 = discretization.field_spaces[field_index].conformity == "H1"
        if not h1:
            raise ValueError(
                "Residual-reaction fluxes require an H1 field whose facet-closure "
                "rows carry the boundary trace."
            )
        flux = SideActionDescriptor(
            owner_id=self.compilation_id,
            field_space_id=descriptor.field_space_id,
            quantity="conormal-flux",
            representation="residual-reaction",
            orientation="outward",
            approximation="variational-reaction",
            side=descriptor.side,
            domain=_facet_subdomain(
                discretization, "exterior_facet", np.asarray(descriptor.facets)
            ),
            revision_id=descriptor.revision_id,
            rule=None,
            trace_degree=None,
            quadrature_exact_degree=None,
        )
        evaluator = _FiniteElementReactionEvaluator(
            self, field_position, trace.support_rows, trace.row_shape
        )
        return PreparedFluxAction(flux, trace, evaluator)

    @checked
    def _traced_field_position(self, trace: PreparedTraceAction, /) -> int:
        """Form position of the field a trace of this problem's discretization acts on."""
        descriptor = trace.descriptor
        discretization = self.discretization
        if descriptor.owner_id != discretization.prepared_id:
            raise ValueError(
                "The trace was prepared by another discretization than this problem's."
            )
        positions = [
            position
            for position, name in enumerate(self.form.field_names)
            if self._field_space_id(name) == descriptor.field_space_id
        ]
        if len(positions) != 1:
            raise ValueError("The trace acts on a field that is not solved by this form.")
        field_index = discretization._field_index(self.form.field_names[positions[0]])
        if not discretization.field_spaces[field_index].vector_space.compatible(
            trace.coefficient_space
        ):
            raise ValueError("The trace acts on another coefficient space.")
        return positions[0]

    def prepare_pointwise_flux(self, trace: PreparedTraceAction, /) -> PreparedFluxAction:
        """Publish the exact pointwise conormal flux at the sites of one value trace.

        Densities `q = n . K grad(u)` of the form's declared `DiffusionAction` and
        `TensorDiffusionAction` terms (summed over the actions whose cell domain
        contains the side cell) at `trace.sites`, with the trace's outward
        normals, evaluated from the discrete field of the side cell
        (`representation="quadrature-values"`, `approximation="exact"`). The
        flux is linear in the full coefficients. Its `trace_degree` is the
        polynomial degree of the flux along the facets, or None for callable
        diffusivities and non-affine side cells. Forms with any other term
        acting on the field (other than mass, source, and boundary terms) are
        refused: their boundary flux law is not declared. The trace must be a
        scalar value trace prepared on the problem's default runtime.
        """
        from .fem._pointwise_flux import prepare_finite_element_pointwise_flux

        return prepare_finite_element_pointwise_flux(
            self, self._traced_field_position(trace), trace
        )

    def certify_flux_stability(self, flux: PreparedFluxAction, /) -> TraceInverseEvidence:
        """Certify the discrete trace-inverse constants of one pointwise flux.

        For every facet of `flux` (published by `prepare_pointwise_flux`) the
        sharp constant `C_F = max ||q(v)||^2_F / a_K(v, v)` over the side cell's
        local space, where `a_K` is the cell energy of the same diffusion terms
        on the owner's own cell rules and `||.||_F` is integrated exactly on a
        Gauss-Legendre facet rule. Requires a polynomial facet flux degree.
        """
        from .fem._pointwise_flux import certify_finite_element_flux_stability

        return certify_finite_element_flux_stability(self, flux)

    def mass_inverted_rate(
        self,
        state: object,
        args: object = None,
        /,
        *,
        mass_coefficient: ArrayLike = 1.0,
        mass_policy: object = None,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> PyTree[Array]:
        """Solve the explicitly selected mass operator for the negative residual."""
        if len(self.form.field_names) != 1:
            raise ValueError("Mass-inverted rates currently require one field.")
        coefficient_ = jnp.asarray(mass_coefficient)
        if coefficient_.shape != ():
            raise ValueError("Mass-inverted rate coefficient must be scalar.")
        context = self._execution_context(args)
        _, mass = self._mass_operators(context, coefficient_, mass_policy)
        weak = jax.tree.map(lambda value: -value, self.residual(state, context))
        primal_mass = FunctionLinearOperator(
            lambda value: self.state_space.inverse_riesz(mass.mv(value)),
            source=self.state_space,
            target=self.state_space,
            properties=OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                    "positive_semidefinite": "construction",
                },
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-mass-inverted-rate",
                    "compilation": self.compilation_id,
                    "runtime": _runtime_id(context),
                }
            ),
        )
        right_hand_side = self.state_space.inverse_riesz(weak)
        return solve(
            LinearSystem(primal_mass),
            right_hand_side,
            policy=linear_policy,
        ).value

    def residual_with_auxiliary(
        self,
        state: object,
        args: object = None,
        /,
    ) -> tuple[PyTree[Array], FiniteElementAuxiliaryEvaluation]:
        from .fem import FiniteElementAuxiliaryEvaluation

        residual = self.residual(state, args)
        if self.form.auxiliary_evaluator is None:
            auxiliary = FiniteElementAuxiliaryEvaluation()
        else:
            context = self._execution_context(args)
            auxiliary = self.form.auxiliary_evaluator(
                self.expand(state, context),
                context,
            )
            if not isinstance(auxiliary, FiniteElementAuxiliaryEvaluation):
                raise TypeError(
                    "Form auxiliary evaluator must return FiniteElementAuxiliaryEvaluation."
                )
        return residual, auxiliary

    def as_nonlinear_problem(self) -> NonlinearSystemProblem:
        if self.form.auxiliary_evaluator is None:
            return NonlinearSystemProblem(
                lambda state, args: self.residual(state, args),
                state_space=self.state_space,
                residual_space=self.residual_space,
                problem_id=self.compilation_id,
            )
        return NonlinearSystemProblem(
            lambda state, args: self.residual_with_auxiliary(state, args),
            has_aux=True,
            validity=lambda state, residual, auxiliary, args: auxiliary.valid,
            state_space=self.state_space,
            residual_space=self.residual_space,
            problem_id=self.compilation_id,
        )

    def linearization_operator(
        self,
        state: object,
        args: object = None,
        /,
    ) -> FunctionLinearOperator:
        state_ = self.state_space.validate(state)
        context = self._execution_context(args)
        properties = (
            self.form.actions[0].properties
            if len(self.form.actions) == 1
            and isinstance(self.form.actions[0], TensorDiffusionAction)
            else OperatorProperties()
        )
        return FunctionLinearOperator(
            lambda direction: run_owned_program(
                self,
                "linearization-action",
                CompiledFiniteElementProblem._linearization_action,
                state_,
                direction,
                context,
            ),
            source=self.state_space,
            target=self.residual_space,
            transpose_action=lambda cotangent: run_owned_program(
                self,
                "linearization-transpose-action",
                CompiledFiniteElementProblem._linearization_transpose_action,
                state_,
                cotangent,
                context,
            ),
            properties=properties,
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-linearization",
                    "compilation": self.compilation_id,
                    "runtime": _runtime_id(context),
                }
            ),
        )

    def _linearization_action(
        self, state: PyTree[Array], direction: PyTree[Array], args: object, /
    ) -> PyTree[Array]:
        def residual(value: PyTree[Array]) -> PyTree[Array]:
            return self._residual(value, args)

        _, image = jax.jvp(residual, (state,), (direction,))
        return image

    def _linearization_transpose_action(
        self, state: PyTree[Array], cotangent: PyTree[Array], args: object, /
    ) -> PyTree[Array]:
        def residual(value: PyTree[Array]) -> PyTree[Array]:
            return self._residual(value, args)

        _, pullback = jax.vjp(residual, state)
        return pullback(cotangent)[0]

    def block_dependency_graph(self, /) -> tuple[tuple[bool, ...], ...]:
        fields = self.form.field_names
        consumed = {
            (fields.index(output_field), fields.index(input_field))
            for action in self.form.actions
            for output_field in _action_output_fields(action)
            for input_field in _action_input_fields(action)
        }
        return tuple(
            tuple((row, column) in consumed for column in range(len(fields)))
            for row in range(len(fields))
        )

    def block_linearization_operator(
        self,
        state: object,
        args: object = None,
        /,
    ) -> BlockLinearOperator:
        if not isinstance(self.state_space, BlockSpace) or not isinstance(
            self.residual_space, BlockSpace
        ):
            raise ValueError("Block linearization requires a product-space form.")
        state_ = self.state_space.validate(state)
        context = self._execution_context(args)
        graph = self.block_dependency_graph()
        rows = []
        for row_index, (target_space, dependencies) in enumerate(
            zip(self.residual_space.spaces, graph, strict=True)
        ):
            row = []
            for column_index, (source_space, present) in enumerate(
                zip(self.state_space.spaces, dependencies, strict=True)
            ):
                if not present:
                    row.append(None)
                    continue

                def block_action(
                    direction: PyTree[Array],
                    row_index_: int = row_index,
                    column_index_: int = column_index,
                ) -> PyTree[Array]:
                    directions = list(self.state_space.zeros())
                    directions[column_index_] = direction
                    image = run_owned_program(
                        self,
                        "linearization-action",
                        CompiledFiniteElementProblem._linearization_action,
                        state_,
                        tuple(directions),
                        context,
                    )
                    return image[row_index_]

                row.append(
                    FunctionLinearOperator(
                        block_action,
                        source=source_space,
                        target=target_space,
                        operator_id=canonical_fingerprint(
                            {
                                "kind": "finite-element-jacobian-block",
                                "compilation": self.compilation_id,
                                "row": row_index,
                                "column": column_index,
                                "runtime": _runtime_id(context),
                            }
                        ),
                    )
                )
            rows.append(tuple(row))
        return BlockLinearOperator(
            tuple(rows),
            source=self.state_space,
            target=self.residual_space,
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-block-linearization",
                    "compilation": self.compilation_id,
                    "runtime": _runtime_id(context),
                    "graph": [list(row) for row in graph],
                }
            ),
        )

    @checked
    def preconditioner_operator(
        self,
        preconditioner_form: FiniteElementForm,
        state: object,
        args: object = None,
        /,
    ) -> BlockLinearOperator | FunctionLinearOperator:
        if preconditioner_form.field_names != self.form.field_names:
            raise ValueError(
                "Preconditioner form fields must exactly match the problem form."
            )
        if any(constraint is not None for constraint in self.constraints):
            raise ValueError(
                "Preconditioner-form binding currently requires unconstrained spaces."
            )
        compiled = CompiledFiniteElementProblem(
            preconditioner_form,
            self.discretization,
            execution_policy=self.execution_policy,
        )
        return (
            compiled.block_linearization_operator(state, args)
            if len(self.form.field_names) > 1
            else compiled.linearization_operator(state, args)
        )

    def exact_diagonal(
        self,
        state: object | None = None,
        args: object = None,
        /,
        *,
        allow_coordinate_fallback: bool = False,
        maximum_coordinate_size: int = 4096,
    ) -> FiniteElementDiagonalData:
        from .fem import FiniteElementDiagonalData

        raw = (
            self.affine_operator(args)
            if state is None
            else self.operator_function(self.state_space.validate(state), args)
        )
        method = "workset"
        if isinstance(raw, SparseCoordinateOperator) and isinstance(
            raw.relation, EdgeRelation
        ):
            relation = raw.relation
            on_diagonal = relation.valid & (
                relation.source_indices == relation.target_indices
            )
            diagonal = (
                jnp.zeros((relation.source_size,), dtype=raw.coefficients.dtype)
                .at[relation.source_indices]
                .add(jnp.where(on_diagonal, raw.coefficients, 0.0))
            )
            method = "sparse-coordinate"
        elif raw.capabilities.diagonal_assembly:
            diagonal = assemble_diagonal(raw)
        else:
            if not allow_coordinate_fallback:
                raise ValueError(
                    "Exact diagonal lowering is unavailable; explicitly enable the "
                    "bounded coordinate-linearization fallback."
                )
            limit = int(maximum_coordinate_size)
            if limit < 1 or self.state_space.size > limit:
                raise ValueError(
                    "Coordinate diagonal fallback exceeds its explicit dimension cap."
                )
            coordinates = jnp.eye(
                self.state_space.size,
                dtype=self.state_space.flatten(self.state_space.zeros()).dtype,
            )

            def column(direction: Array) -> Array:
                image = raw.mv(self.state_space.unflatten(direction))
                return self.residual_space.flatten(image)

            matrix_columns = jax.vmap(column)(coordinates)
            diagonal = self.state_space.unflatten(jnp.diag(matrix_columns))
            method = "coordinate-linearization"
        return FiniteElementDiagonalData(
            diagonal,
            method,
            raw.operator_id,
        )

    def preconditioner_data(
        self,
        state: object | None = None,
        args: object = None,
        /,
    ) -> FiniteElementPreconditionerData:
        from .fem import FiniteElementPreconditionerData

        diagonal_data = self.exact_diagonal(
            state,
            args,
            allow_coordinate_fallback=False,
        )
        diagonal = diagonal_data.diagonal
        graph = (
            self.block_dependency_graph()
            if len(self.form.field_names) > 1
            else ((True,),)
        )
        return FiniteElementPreconditionerData(
            diagonal,
            graph,
            tuple(workset.workset_id for workset in self._workset_program.worksets),
        )

    def assemble_tangent(
        self,
        state: object,
        args: object = None,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> AbstractSparseLinearOperator:
        """Assemble the exact sparse CSR tangent ``dR/du`` at ``(state, args)``."""
        from .fem._tangent_assembly import assemble_finite_element_tangent

        return assemble_finite_element_tangent(self, state, args, policy=policy)

    def plan_tangent_assembly(
        self,
        state: object,
        args: object = None,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> PreparedFiniteElementTangent:
        """Plan symbolic CSR tangent assembly and evaluate it at ``(state, args)``."""
        from .fem._tangent_assembly import plan_finite_element_tangent

        return plan_finite_element_tangent(self, state, args, policy=policy)

    def refresh_tangent_assembly(
        self,
        prepared: PreparedFiniteElementTangent,
        state: object,
        args: object = None,
        /,
    ) -> PreparedFiniteElementTangent:
        """Refresh numeric CSR tangent entries at a new ``state`` in O(nnz)."""
        from .fem._tangent_assembly import refresh_finite_element_tangent

        return refresh_finite_element_tangent(prepared, self, state, args)

    def _supports_sparse_tangent_assembly(self, /) -> bool:
        if self.execution_policy.realization != "sparse" or not isinstance(
            self.discretization, FiniteElementDiscretization
        ):
            return False
        if not all(
            _action_supports_sparse_tangent(action, self.discretization)
            for action in self.form.actions
        ):
            return False
        if any(constraint is not None for constraint in self.constraints):
            return self.constraint_map is not None and _is_structurally_sparse_operator(
                self.constraint_map.prolongation
            )
        return True

    def operator_function(self, state: object, args: object) -> AbstractLinearOperator:
        traced = any(
            isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves((state, args))
        )
        if not traced and self._supports_sparse_tangent_assembly():
            return self.assemble_tangent(state, args)
        if len(self.form.field_names) > 1:
            return self.block_linearization_operator(state, args)
        return self.linearization_operator(state, args)

    def lagged_update(
        self,
        /,
        *,
        linear_policy: LinearSolvePolicy | None = None,
        damping: float = 1.0,
    ) -> LaggedLinearSolveUpdate:
        return LaggedLinearSolveUpdate(
            self.operator_function,
            linear_policy=linear_policy,
            damping=damping,
            update_id=canonical_fingerprint(
                {
                    "kind": "finite-element-lagged-update",
                    "compilation": self.compilation_id,
                }
            ),
        )

    def solve_adjoint(
        self,
        solution: ArrayLike,
        cotangent: ArrayLike,
        args: object = None,
        /,
        *,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> LinearSolveResult:
        raw_jacobian = self.linearization_operator(solution, args)
        primal_jacobian = FunctionLinearOperator(
            lambda direction: self.state_space.inverse_riesz(raw_jacobian.mv(direction)),
            source=self.state_space,
            target=self.state_space,
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-primal-jacobian",
                    "compilation": self.compilation_id,
                }
            ),
        )
        adjoint_operator = adjoint(primal_jacobian)
        return solve(
            LinearSystem(adjoint_operator),
            self.state_space.validate(cotangent),
            policy=linear_policy,
        )

    def _structural_affine_operator(
        self, args: object = None, /
    ) -> AbstractLinearOperator | None:
        if self.constraint is not None:
            return None
        return self._structural_full_operator(args)

    def _is_sparse_affine_tangent_form(self, /) -> bool:
        return (
            self.execution_policy.realization == "sparse"
            and isinstance(self.discretization, FiniteElementDiscretization)
            and len(self.form.field_names) == 1
            and all(_is_affine_tangent_action(action) for action in self.form.actions)
        )

    def _sparse_affine_operator(
        self, args: object = None, /
    ) -> SparseCoordinateOperator | None:
        """Exact sparse storage of the affine operator on the state space.

        Both coordinate-selection (Dirichlet) constraints and general structurally
        sparse prolongations (hanging nodes, periodic couplings, linear MPCs) are
        reduced via ``ConstraintMap.reduce_sparse_operator`` without densifying.
        Returns ``None`` when no structurally sparse lowering or reduction exists.
        """
        full = self._structural_full_operator(args)
        if full is not None:
            if self.constraint is None:
                assembled = assemble_sparse(full)
                if not isinstance(assembled, SparseCoordinateOperator):
                    raise TypeError("Sparse assembly did not produce coordinate storage.")
                return assembled
            if not _is_structurally_sparse_operator(self.constraint.prolongation):
                return None
            return self.constraint.reduce_sparse_operator(full)
        if (
            self._is_sparse_affine_tangent_form()
            and self._supports_sparse_tangent_assembly()
        ):
            tangent = self.assemble_tangent(self.state_space.zeros(), args)
            if not isinstance(tangent, SparseCoordinateOperator):
                raise TypeError(
                    "Sparse tangent assembly did not produce coordinate storage."
                )
            return tangent
        return None

    def _assembly_operator(self, args: object = None, /) -> AbstractLinearOperator:
        """Operator for explicit sparse assembly, including general sparse MPC reduction."""
        if self.constraint is not None or self._structural_full_operator(args) is None:
            sparse = self._sparse_affine_operator(args)
            if sparse is not None:
                return sparse
        return self.affine_operator(args)

    def _structural_full_operator(
        self, args: object = None, /
    ) -> AbstractLinearOperator | None:
        if (
            self.execution_policy.realization != "sparse"
            or len(self.form.field_names) != 1
        ):
            return None
        # Sparse realization is offered only by finite-element local providers.
        discretization = cast(FiniteElementDiscretization, self.discretization)
        context = self._execution_context(args)
        if _runtime_id(context) != discretization.default_runtime.runtime_id:
            return None
        # Classify every action before assembling, and assemble only the
        # structural operators the form uses.
        terms: list[tuple[bool, Array] | TensorDiffusionAction | CellResidualAction] = []
        for action in self.form.actions:
            if any(isinstance(rule, EmbeddedQuadrature) for _, rule in action.rules):
                return None
            if isinstance(action, TensorDiffusionAction) or _is_structural_elasticity(
                action
            ):
                terms.append(action)
            elif (
                isinstance(action, DiffusionAction)
                and action.domain is None
                and not action.rules
                and action.diffusivity.constant
                and action.diffusivity.value.shape == ()
            ):
                terms.append((False, action.diffusivity.value))
            elif (
                isinstance(action, MassAction)
                and action.domain is None
                and not action.rules
                and action.coefficient.constant
                and action.coefficient.value.shape == ()
            ):
                terms.append((True, action.coefficient.value))
            elif isinstance(action, (SourceAction, BoundaryLoadAction)):
                continue
            else:
                return None
        if not terms:
            return None
        kinds = tuple(sorted({term[0] for term in terms if isinstance(term, tuple)}))
        structural = (
            dict(
                zip(
                    kinds,
                    discretization._field_operators(
                        self.form.field_name, _finite_element_runtime(context), kinds
                    ),
                    strict=True,
                )
            )
            if kinds
            else {}
        )
        full_space = self.full_space
        shaped = bool(discretization.dof_maps[self.field_index].component_shape)

        def on_field_space(operator: SparseLinearMap, /) -> AbstractLinearOperator:
            # Structural maps scatter to flat ``dof * C + component`` coordinates;
            # vector fields act on their ``(dof, component)`` field space.
            if not shaped:
                return operator
            return SparseCoordinateOperator(
                operator.relation,
                operator.coefficients,
                source=full_space,
                target=full_space,
                properties=operator.properties,
                operator_id=canonical_fingerprint(
                    {
                        "kind": "finite-element-field-space-operator",
                        "operator": operator.operator_id,
                        "space": full_space.space_id,
                    }
                ),
            )

        operators = [
            on_field_space(
                _assemble_tensor_diffusion_action(term, discretization, context)
            )
            if isinstance(term, TensorDiffusionAction)
            else on_field_space(
                _assemble_linear_elasticity_action(term, discretization, context)
            )
            if isinstance(term, CellResidualAction)
            else term[1] * on_field_space(structural[term[0]])
            for term in terms
        ]
        result = operators[0]
        for operator in operators[1:]:
            result = result + operator
        return result

    def affine_operator(self, args: object = None, /) -> AbstractLinearOperator:
        """Return exact structural storage or linearize the authoritative program."""
        structural = self._structural_affine_operator(args)
        if structural is not None:
            return structural
        zero = self.state_space.zeros()
        return (
            self.block_linearization_operator(zero, args)
            if len(self.form.field_names) > 1
            else self.linearization_operator(zero, args)
        )

    def to_scipy_csr(
        self,
        args: object = None,
        /,
        *,
        state: object | None = None,
    ) -> sp.csr_array:
        """Assemble exact sparse coordinates and convert them directly to SciPy CSR.

        When ``state`` is supplied, assembles the exact sparse tangent ``dR/du``
        at ``(state, args)``. Both strong Dirichlet constraints and general
        structurally sparse MPC prolongations are reduced sparsely onto the
        state space.
        """
        import scipy.sparse as sp

        if state is not None:
            sparse = self.assemble_tangent(state, args)
        else:
            operator = self._assembly_operator(args)
            plan = plan_sparse_assembly(operator)
            if plan.uses_materialization:
                raise ValueError(
                    "Direct SciPy CSR conversion requires a structurally sparse lowering."
                )
            sparse = prepare_sparse_assembly(plan, operator).operator
        if not isinstance(sparse, SparseCoordinateOperator):
            raise TypeError("Sparse assembly did not produce coordinate storage.")
        relation = sparse.relation
        if isinstance(relation, RowRelation):
            relation = relation.as_edge_relation()
        elif not isinstance(relation, EdgeRelation):
            raise TypeError("Sparse coordinate storage has an unknown relation type.")
        valid = np.asarray(relation.valid, dtype=np.bool_)
        rows = np.asarray(relation.target_indices)[valid]
        columns = np.asarray(relation.source_indices)[valid]
        values = np.asarray(sparse.coefficients)[valid]
        return sp.coo_array(
            (values, (rows, columns)),
            shape=(relation.target_size, relation.source_size),
        ).tocsr()

    def sparse_assembly_plan(
        self,
        args: object = None,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> SparseAssemblyPlan:
        return plan_sparse_assembly(self._assembly_operator(args), policy)

    def prepare_sparse_assembly(
        self,
        args: object = None,
        /,
        *,
        plan: SparseAssemblyPlan | None = None,
        policy: SparseAssemblyPolicy | None = None,
    ) -> PreparedSparseAssembly:
        operator = self._assembly_operator(args)
        selected_plan = plan_sparse_assembly(operator, policy) if plan is None else plan
        return prepare_sparse_assembly(selected_plan, operator)

    def _default_nullspace_subspace(self, /) -> LinearSubspace | None:
        if any(constraint is not None for constraint in self.constraints):
            return None
        action_ids = {action.action_id for action in self.form.actions}
        if len(self.form.field_names) > 1 and (
            {"stokes-momentum", "stokes-incompressibility"} <= action_ids
            or {"darcy-flux", "darcy-mass-balance"} <= action_ids
        ):
            pressure_index = 1
            blocks = list(self.state_space.zeros())
            blocks[pressure_index] = jnp.ones_like(blocks[pressure_index])
            basis = self.state_space.flatten(tuple(blocks))[:, None]
            return LinearSubspace(
                self.state_space,
                basis,
                subspace_id=canonical_fingerprint(
                    {
                        "kind": "finite-element-pressure-nullspace",
                        "compilation": self.compilation_id,
                    }
                ),
            )
        if "elasticity" in action_ids and len(self.form.field_names) == 1:
            zero = self.state_space.zeros()
            if zero.ndim != 2 or zero.shape[1] not in (2, 3):
                return None
            dimension = zero.shape[1]
            # Rigid-body modes read FE DOF coordinates; this default is FE-only.
            discretization = cast(FiniteElementDiscretization, self.discretization)
            coordinates = discretization.dof_maps[self.field_index].evaluate_coordinates(
                discretization.default_runtime.coordinates
            )
            modes = []
            for component in range(dimension):
                mode = jnp.zeros_like(zero).at[:, component].set(1.0)
                modes.append(self.state_space.flatten(mode))
            if dimension == 2:
                rotation = jnp.stack((-coordinates[:, 1], coordinates[:, 0]), axis=-1)
                modes.append(self.state_space.flatten(rotation))
            else:
                for axis in range(3):
                    vector = jnp.zeros((3,), dtype=zero.dtype).at[axis].set(1.0)
                    rotation = jnp.cross(
                        jnp.broadcast_to(vector, coordinates.shape), coordinates
                    )
                    modes.append(self.state_space.flatten(rotation))
            return LinearSubspace(
                self.state_space,
                jnp.stack(tuple(modes), axis=1),
                subspace_id=canonical_fingerprint(
                    {
                        "kind": "finite-element-rigid-nullspace",
                        "compilation": self.compilation_id,
                        "dimension": dimension,
                    }
                ),
            )
        scalar_diffusion = (
            len(self.form.field_names) == 1
            and any(
                isinstance(action, (DiffusionAction, TensorDiffusionAction))
                for action in self.form.actions
            )
            and all(
                isinstance(
                    action,
                    (
                        DiffusionAction,
                        TensorDiffusionAction,
                        SourceAction,
                        BoundaryLoadAction,
                    ),
                )
                for action in self.form.actions
            )
        )
        if scalar_diffusion and self.state_space.zeros().ndim == 1:
            return LinearSubspace(
                self.state_space,
                jnp.ones(
                    (self.state_space.size, 1), dtype=self.state_space.zeros().dtype
                ),
                subspace_id=canonical_fingerprint(
                    {
                        "kind": "finite-element-constant-nullspace",
                        "compilation": self.compilation_id,
                    }
                ),
            )
        return None

    def right_hand_side(self, args: object = None, /) -> PyTree[Array]:
        """Return ``b`` of the affine system ``A z = b`` on the state space.

        ``b`` is the inverse-Riesz image of ``-R(0)``. Under strong constraints
        it carries the eliminated lift columns ``-P^T (A g - f)``, so one prepared
        solve of `linear_system` serves every lift ``g`` supplied through a
        `FiniteElementExecutionContext`. It runs as one compiled program per
        problem.
        """
        return run_owned_program(
            self,
            "right-hand-side",
            CompiledFiniteElementProblem._right_hand_side,
            args,
        )

    def _right_hand_side(self, args: object, /) -> PyTree[Array]:
        zero = self.state_space.zeros()
        return self.state_space.inverse_riesz(
            jax.tree.map(lambda value: -value, self._residual(zero, args))
        )

    def linear_system(
        self,
        args: object = None,
        /,
        *,
        nullspace_policy: NullspacePolicy | None = None,
        storage: Literal["action", "sparse"] = "action",
    ) -> tuple[LinearSystem, object]:
        """Return the affine system ``A z = b`` on the (reduced) state space.

        ``storage="action"`` exposes ``A`` as a matrix-free action.
        ``storage="sparse"`` hands exact sparse coordinates to the solver: the
        structural sparse operator, with strong Dirichlet coordinates eliminated
        (free-by-free block kept sparse, constrained columns moved into ``b``
        through the lift). It suits sparse direct methods, the native sparse
        factorization (`SparseFactorizationPreconditionerBuilder`) and
        preconditioned Krylov methods; prepare it once and reuse the factor for
        many right-hand sides from `right_hand_side`. It refuses forms without a
        structural sparse lowering, matrix-free realization, non-Euclidean
        state spaces, and constraints that are not coordinate selections.
        """
        if storage not in ("action", "sparse"):
            raise ValueError("storage must be 'action' or 'sparse'.")
        properties = self.form.declared_properties
        primal_operator: AbstractLinearOperator
        if storage == "sparse":
            state_space = self.state_space
            if not isinstance(state_space, ArraySpace) or not isinstance(
                state_space.pairing, EuclideanPairing
            ):
                raise ValueError(
                    "Sparse linear systems require one Euclidean array state space."
                )
            sparse = self._sparse_affine_operator(args)
            if sparse is None:
                raise ValueError(
                    "Sparse linear systems require sparse realization of one field "
                    "with structural sparse actions on the default runtime and, "
                    "when constrained, a structurally sparse constraint."
                )
            primal_operator = SparseCoordinateOperator(
                sparse.relation,
                sparse.coefficients,
                source=state_space,
                target=state_space,
                properties=_merged_properties(properties, sparse.properties),
                operator_id=canonical_fingerprint(
                    {
                        "kind": "sparse-finite-element-affine-operator",
                        "compilation": self.compilation_id,
                        "operator": sparse.operator_id,
                    }
                ),
            )
        else:
            raw_operator = self.affine_operator(args)
            primal_operator = FunctionLinearOperator(
                lambda state: self.state_space.inverse_riesz(raw_operator.mv(state)),
                source=self.state_space,
                target=self.state_space,
                properties=properties,
                operator_id=canonical_fingerprint(
                    {
                        "kind": "riesz-finite-element-affine-operator",
                        "compilation": self.compilation_id,
                    }
                ),
            )
        if nullspace_policy is None and _pure_neumann_sipg(self.form):
            constant_modes = _sipg_constant_subspace(
                self.form,
                # Construction rejects SIPG facet actions on non-FE discretizations.
                cast(FiniteElementDiscretization, self.discretization),
                self.state_space,
            )
            certificate = KernelCertificate(
                primal_operator,
                constant_modes,
                evidence="verified",
                scope="numerical",
                complete=True,
                tolerance=1.0e-9,
            )
            nullspace_policy = NullspacePolicy(
                right=constant_modes,
                left=constant_modes,
                certificate=certificate,
                compatibility="error",
                gauge="minimum-norm",
            )
        if nullspace_policy is None:
            default_modes = self._default_nullspace_subspace()
            if default_modes is not None:
                certificate = KernelCertificate(
                    primal_operator,
                    default_modes,
                    evidence="verified",
                    left=default_modes,
                    scope="numerical",
                    complete=True,
                    tolerance=1.0e-9,
                )
                nullspace_policy = NullspacePolicy(
                    right=default_modes,
                    left=default_modes,
                    certificate=certificate,
                    compatibility="error",
                    gauge="minimum-norm",
                )
        right_hand_side = self.right_hand_side(args)
        return (
            LinearSystem(
                primal_operator,
                nullspace_policy=nullspace_policy,
            ),
            right_hand_side,
        )

    def _compile_unit_mass_problem(
        self,
        mass_policy: object = None,
        /,
    ) -> CompiledFiniteElementProblem:
        from .fem._execution import FiniteElementMassPolicy

        policy = FiniteElementMassPolicy() if mass_policy is None else mass_policy
        if not isinstance(policy, FiniteElementMassPolicy):
            raise TypeError("mass_policy must be FiniteElementMassPolicy or None.")
        local_kernel = "collocated" if policy.kind == "collocated_diagonal" else "auto"
        mass_rules = {}
        # Unit-mass quadrature selection reads FE element storage; it is FE-only.
        discretization = cast(FiniteElementDiscretization, self.discretization)
        field_index = discretization._field_index(self.form.field_name)
        if policy.kind in ("exact", "lumped"):
            from ..integration import (
                GaussLegendreRule,
                ReferenceHexahedronRule,
                ReferenceQuadrilateralRule,
                ReferenceTetrahedronRule,
                ReferenceTriangleRule,
            )

            for block, element, coordinate_element in zip(
                discretization.mesh.blocks,
                discretization.elements[field_index],
                discretization.coordinate_elements,
                strict=True,
            ):
                exact_degree = 2 * element.degree + element.topological_dimension * max(
                    # ty: ignore[unresolved-attribute]
                    coordinate_element.degree - 1,
                    0,
                )
                count = max(2, (exact_degree + 2) // 2)
                if block.cell_kind == "triangle":
                    count = max(count, (exact_degree + 3) // 2)
                    rule = ReferenceTriangleRule(GaussLegendreRule(count))
                elif block.cell_kind == "tetrahedron":
                    count = max(count, (exact_degree + 4) // 2)
                    rule = ReferenceTetrahedronRule(GaussLegendreRule(count))
                elif block.cell_kind == "quadrilateral":
                    tensor_degree = (
                        2 * element.degree
                        # ty: ignore[unresolved-attribute]
                        + element.topological_dimension * coordinate_element.degree
                        - 1
                    )
                    count = max(2, (tensor_degree + 2) // 2)
                    rule = ReferenceQuadrilateralRule(GaussLegendreRule(count))
                elif block.cell_kind == "hexahedron":
                    tensor_degree = (
                        2 * element.degree
                        # ty: ignore[unresolved-attribute]
                        + element.topological_dimension * coordinate_element.degree
                        - 1
                    )
                    count = max(2, (tensor_degree + 2) // 2)
                    rule = ReferenceHexahedronRule(GaussLegendreRule(count))
                else:
                    raise ValueError("Unsupported finite-element mass cell kind.")
                mass_rules[block.name] = rule
        if policy.kind == "collocated_diagonal":
            from ..integration import (
                GaussLobattoLegendreRule,
                ReferenceHexahedronRule,
                ReferenceQuadrilateralRule,
            )

            for block, element in zip(
                discretization.mesh.blocks,
                discretization.elements[field_index],
                strict=True,
            ):
                nodes = np.asarray(element.reference_nodes)
                counts = tuple(
                    np.unique(nodes[:, axis]).size for axis in range(nodes.shape[1])
                )
                if (
                    element.family != "TensorProductLagrange"
                    or element.representation != "point_value"
                    or len(set(counts)) != 1
                ):
                    raise ValueError(
                        "Collocated diagonal mass requires isotropic point-value tensor elements."
                    )
                axis_rule = GaussLobattoLegendreRule(counts[0])
                rule = (
                    ReferenceQuadrilateralRule(axis_rule)
                    if block.cell_kind == "quadrilateral"
                    else ReferenceHexahedronRule(axis_rule)
                )
                rule_nodes = np.unique(
                    np.asarray(_reference_rule_data(rule).points)[:, 0]
                )
                if not np.allclose(
                    np.unique(nodes[:, 0]), rule_nodes, rtol=0.0, atol=2.0e-13
                ):
                    raise ValueError(
                        "Collocated diagonal mass requires Gauss--Lobatto nodes."
                    )
                mass_rules[block.name] = rule
        mass_action = MassAction(
            self.form.field_name,
            _UNIT_MASS_COEFFICIENT,
            rules=mass_rules,
            action_id="compiled-dynamics-mass",
        )
        mass_form = FiniteElementForm(
            "compiled-dynamics-mass",
            self.form.field_name,
            (mass_action,),
            properties=OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                    "positive_semidefinite": "construction",
                },
            ),
        )
        return CompiledFiniteElementProblem(
            mass_form,
            self.discretization,
            execution_policy=FiniteElementExecutionPolicy(
                realization="matrix_free",
                local_kernel=local_kernel,
                accumulation=self.execution_policy.accumulation,
            ),
        )

    def _mass_operators(
        self,
        context: FiniteElementExecutionContext,
        coefficient: Array,
        mass_policy: object = None,
        compiled_mass: CompiledFiniteElementProblem | None = None,
        /,
    ) -> tuple[AbstractLinearOperator, AbstractLinearOperator]:
        from .fem._execution import FiniteElementMassPolicy

        policy = FiniteElementMassPolicy() if mass_policy is None else mass_policy
        if not isinstance(policy, FiniteElementMassPolicy):
            raise TypeError("mass_policy must be FiniteElementMassPolicy or None.")
        coefficient = eqx.error_if(
            coefficient,
            jnp.any(~jnp.isfinite(coefficient) | (jnp.real(coefficient) <= 0.0)),
            "Finite-element mass coefficient must be positive and finite.",
        )
        mass_problem = (
            self._compile_unit_mass_problem(policy)
            if compiled_mass is None
            else compiled_mass
        )
        if not isinstance(mass_problem, CompiledFiniteElementProblem):
            raise TypeError("compiled_mass must be CompiledFiniteElementProblem or None.")
        unit_mass = mass_problem.linearization_operator(
            mass_problem.state_space.zeros(),
            context,
        )
        full_mass = FunctionLinearOperator(
            lambda value: jax.tree.map(
                lambda image: coefficient * image,
                unit_mass.mv(value),
            ),
            source=self.full_space,
            target=DualSpace(self.full_space),
            transpose_action=lambda value: jax.tree.map(
                lambda image: coefficient * image,
                unit_mass.transpose_mv(value),
            ),
            properties=OperatorProperties(),
            operator_id=canonical_fingerprint(
                {
                    "kind": "scaled-finite-element-mass",
                    "compilation": self.compilation_id,
                    "unit_mass": unit_mass.operator_id,
                }
            ),
        )
        if policy.kind != "exact":
            ones = jax.tree.map(jnp.ones_like, self.full_space.zeros())
            diagonal = full_mass.mv(ones)
            invalid = jax.tree.reduce(
                lambda left, right: left | right,
                jax.tree.map(
                    lambda value: jnp.any(
                        ~jnp.isfinite(value) | (jnp.real(value) <= 0.0)
                    ),
                    diagonal,
                ),
                initializer=jnp.asarray(False),
            )
            diagonal = jax.tree.map(
                lambda value: eqx.error_if(
                    value,
                    invalid,
                    "Diagonal finite-element mass must be positive and finite.",
                ),
                diagonal,
            )
            full_mass = FunctionLinearOperator(
                lambda value: jax.tree.map(
                    lambda diagonal_, value_: diagonal_ * value_,
                    diagonal,
                    value,
                ),
                source=self.full_space,
                target=DualSpace(self.full_space),
                transpose_action=lambda value: jax.tree.map(
                    lambda diagonal_, value_: diagonal_ * value_,
                    diagonal,
                    value,
                ),
                properties=OperatorProperties(),
                operator_id=canonical_fingerprint(
                    {
                        "kind": "diagonal-finite-element-mass",
                        "compilation": self.compilation_id,
                        "policy": policy.policy_id,
                    }
                ),
            )
        if self.constraint is None:
            return full_mass, full_mass
        constraint_map = self.constraint
        reduced_mass = FunctionLinearOperator(
            lambda reduced: constraint_map.pullback_dual(
                full_mass.mv(constraint_map.homogeneous_correction(reduced))
            ),
            source=constraint_map.reduced_space,
            target=DualSpace(constraint_map.reduced_space),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constrained-finite-element-mass",
                    "compilation": self.compilation_id,
                    "runtime": _runtime_id(context),
                    "policy": policy.policy_id,
                }
            ),
        )
        return full_mass, reduced_mass

    def prepare_mass(self, /, *, mass_policy: object = None) -> PreparedFiniteElementMass:
        """Compile the unit capacity form once, outside any runtime trace.

        ``mass_policy`` is a ``FiniteElementMassPolicy`` (exact by default). The
        returned product evaluates ``coefficient * M`` for runtime arguments.
        """
        from .fem._execution import FiniteElementMassPolicy

        policy = FiniteElementMassPolicy() if mass_policy is None else mass_policy
        if not isinstance(policy, FiniteElementMassPolicy):
            raise TypeError("mass_policy must be FiniteElementMassPolicy or None.")
        return PreparedFiniteElementMass(
            self, self._compile_unit_mass_problem(policy), policy
        )

    def as_dae_system(
        self,
        /,
        *,
        mass_coefficient: ArrayLike = 1.0,
        mass_policy: object = None,
        system_id: str | None = None,
    ) -> DifferentialAlgebraicSystem:
        coefficient_ = jnp.asarray(mass_coefficient)
        if coefficient_.shape != ():
            raise ValueError("FE DAE mass_coefficient must be scalar.")
        structure = self.state_space.structure()
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "finite-element-dae",
                    "compilation": self.compilation_id,
                }
            )
            if system_id is None
            else str(system_id)
        )
        # Host compilation of the unit capacity form stays outside the traced
        # residual and mass callbacks.
        compiled_mass = self._compile_unit_mass_problem(mass_policy)

        def execution_context(
            time: ArrayLike, args: object
        ) -> FiniteElementExecutionContext:
            base = self._execution_context(args)
            return FiniteElementExecutionContext(
                base.runtime,
                time=time,
                lift=base.lift,
                lift_rate=base.lift_rate,
                lift_acceleration=base.lift_acceleration,
                metric_data=base.metric_data,
                user_args=base.user_args,
            )

        def mass_matrix(
            time: ArrayLike, state: object, args: object
        ) -> AbstractLinearOperator:
            context = execution_context(time, args)
            _, reduced_mass = self._mass_operators(
                context, coefficient_, mass_policy, compiled_mass
            )
            return reduced_mass

        def vector_field(time: ArrayLike, state: object, args: object) -> PyTree[Array]:
            context = execution_context(time, args)
            full_mass, _ = self._mass_operators(
                context, coefficient_, mass_policy, compiled_mass
            )
            residual = self.residual(state, context)
            if self.constraint is not None and context.lift_rate is not None:
                lift_rate = self.full_space.validate(context.lift_rate)
                residual = residual + self.constraint.pullback_dual(
                    full_mass.mv(lift_rate)
                )
            return -residual

        return DifferentialAlgebraicSystem.from_mass_matrix(
            mass_matrix,
            vector_field,
            state_shape=structure.shape,
            structure=DAEStructure(("differential",), component_axis=None),
            system_id=identifier,
        )

    def as_second_order_system(
        self,
        /,
        *,
        mass_coefficient: ArrayLike = 1.0,
        mass_policy: object = None,
        damping_coefficient: ArrayLike = 0.0,
        system_id: str | None = None,
    ) -> SecondOrderDifferentialSystem:
        mass_ = jnp.asarray(mass_coefficient)
        damping_ = jnp.asarray(damping_coefficient)
        if mass_.shape != () or damping_.shape != ():
            raise ValueError("Second-order mass and damping coefficients must be scalar.")
        structure = self.state_space.structure()
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "finite-element-second-order-system",
                    "compilation": self.compilation_id,
                }
            )
            if system_id is None
            else str(system_id)
        )
        compiled_mass = self._compile_unit_mass_problem(mass_policy)

        def residual(
            time: ArrayLike,
            configuration: object,
            velocity: PyTree[Array],
            acceleration: PyTree[Array],
            args: object,
        ) -> PyTree[Array]:
            base = self._execution_context(args)
            context = FiniteElementExecutionContext(
                base.runtime,
                time=time,
                lift=base.lift,
                lift_rate=base.lift_rate,
                lift_acceleration=base.lift_acceleration,
                metric_data=base.metric_data,
                user_args=base.user_args,
            )
            full_mass, reduced_mass = self._mass_operators(
                context, mass_, mass_policy, compiled_mass
            )
            value = (
                reduced_mass.mv(acceleration)
                + damping_ * reduced_mass.mv(velocity)
                + self.residual(configuration, context)
            )
            if self.constraint is not None and context.lift_rate is not None:
                value = value + damping_ * self.constraint.pullback_dual(
                    full_mass.mv(self.full_space.validate(context.lift_rate))
                )
            if self.constraint is not None and context.lift_acceleration is not None:
                value = value + self.constraint.pullback_dual(
                    full_mass.mv(self.full_space.validate(context.lift_acceleration))
                )
            return self.state_space.inverse_riesz(value)

        return SecondOrderDifferentialSystem(
            residual,
            state_shape=structure.shape,
            system_id=identifier,
        )

    def as_generalized_eigenproblem(
        self,
        args: object = None,
        /,
        *,
        mass_coefficient: ArrayLike = 1.0,
        mass_policy: object = None,
    ) -> GeneralizedEigenproblem:
        context = self._execution_context(args)
        raw_stiffness = self.affine_operator(context)
        _, raw_mass = self._mass_operators(
            context,
            jnp.asarray(mass_coefficient),
            mass_policy,
        )
        properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        stiffness = FunctionLinearOperator(
            lambda state: self.state_space.inverse_riesz(raw_stiffness.mv(state)),
            source=self.state_space,
            target=self.state_space,
            properties=properties,
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-eigen-stiffness",
                    "compilation": self.compilation_id,
                }
            ),
        )
        mass = FunctionLinearOperator(
            lambda state: self.state_space.inverse_riesz(raw_mass.mv(state)),
            source=self.state_space,
            target=self.state_space,
            properties=OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                    "positive_semidefinite": "construction",
                },
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "finite-element-eigen-mass",
                    "compilation": self.compilation_id,
                }
            ),
        )
        return GeneralizedEigenproblem(stiffness, mass)


@final
class PreparedFiniteElementMass(StrictModule, NonTrainableState):
    """Host-compiled unit capacity form of one compiled finite-element problem.

    ``operator(args, coefficient=c)`` is ``c * M`` evaluated with the runtime
    arguments (execution context) of the owner, without host preparation, so it
    may run inside traced residuals. The full operator maps full coefficients
    to full-row covectors; the reduced one is ``P^T M P`` in solve coordinates.
    """

    problem: CompiledFiniteElementProblem
    unit_mass: CompiledFiniteElementProblem
    mass_policy: object

    def operator(
        self,
        args: object = None,
        /,
        *,
        coefficient: ArrayLike = 1.0,
        return_full: bool = False,
    ) -> AbstractLinearOperator:
        coefficient_ = jnp.asarray(coefficient)
        if coefficient_.shape != ():
            raise ValueError("FE mass coefficient must be scalar.")
        full_mass, reduced_mass = self.problem._mass_operators(
            self.problem._execution_context(args),
            coefficient_,
            self.mass_policy,
            self.unit_mass,
        )
        return full_mass if return_full else reduced_mass


@final
class _FiniteElementReactionEvaluator(AbstractSideFluxEvaluator):
    """Full weak residual of one compiled FE problem on the rows of one side.

    ``row_shape`` is the traced field's row layout: the residual's leading
    axes that ``rows`` index after C-order flattening.
    """

    problem: CompiledFiniteElementProblem
    rows: Array
    field_position: int = eqx.field(static=True)
    row_shape: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        problem: CompiledFiniteElementProblem,
        field_position: int,
        rows: ArrayLike,
        row_shape: tuple[int, ...],
        /,
    ) -> None:
        if not 0 <= field_position < len(problem.form.field_names):
            raise ValueError("field_position must name one field of the form.")
        self.problem = problem
        self.rows = jnp.asarray(rows, dtype=jnp.int32)
        self.field_position = field_position
        self.row_shape = row_shape

    @property
    def state_space(self) -> AbstractVectorSpace:
        return self.problem.full_space

    def evaluate(self, state: PyTree[Array], args: object, /) -> Array:
        residual = self.problem.full_residual(state, args)
        if len(self.problem.form.field_names) != 1:
            residual = residual[self.field_position]
        values = jnp.asarray(residual)
        count = len(self.row_shape)
        return values.reshape((prod(self.row_shape), *values.shape[count:]))[self.rows]


def compile_finite_element_problem(
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization | FiniteElementHPEpoch,
    /,
    *,
    constraint: ConstraintMap
    | AbstractDiscreteDirichletConstraint
    | FiniteElementLinearConstraint
    | None = None,
    dirichlet_values: ArrayLike | Callable[[Array], ArrayLike] | None = None,
    constraints: Mapping[
        str,
        ConstraintMap
        | AbstractDiscreteDirichletConstraint
        | FiniteElementLinearConstraint,
    ]
    | None = None,
    dirichlet_values_by_field: Mapping[str, ArrayLike | Callable[[Array], ArrayLike]]
    | None = None,
    execution_policy: FiniteElementExecutionPolicy | None = None,
) -> CompiledFiniteElementProblem:
    if isinstance(discretization, FiniteElementHPEpoch):
        epoch = discretization
        if epoch.discretization is None:
            raise ValueError("Compiled hp epochs require one prepared discretization.")
        resolved_constraints = {} if constraints is None else dict(constraints)
        for field_name, plan in epoch.constraints:
            if field_name not in resolved_constraints:
                resolved_constraints[field_name] = FiniteElementLinearConstraint(
                    field_name,
                    finite_element_hp_constraint(
                        epoch.discretization,
                        field_name,
                        cast(FiniteElementHPTraceConstraintPlan, plan),
                    ),
                )
        interior_domain, exterior_domain = finite_element_hp_domains(epoch)
        discretization = eqx.tree_at(
            lambda value: (
                value.interior_facet_domain,
                value.exterior_facet_domain,
            ),
            epoch.discretization,
            (interior_domain, exterior_domain),
        )
        constraints = resolved_constraints
    return CompiledFiniteElementProblem(
        form,
        discretization,
        constraint=constraint,
        dirichlet_values=dirichlet_values,
        constraints=constraints,
        dirichlet_values_by_field=dirichlet_values_by_field,
        execution_policy=execution_policy,
    )


def compile_finite_element_functional(
    functional: Functional,
    discretization: AbstractPreparedLocalDiscretization | FiniteElementHPEpoch,
    /,
    *,
    fields: Mapping[str, str],
    regions: Mapping[str, IntegrationDomain | None],
    rules: Mapping[
        str,
        Mapping[str, ReferenceRule] | Sequence[tuple[str, ReferenceRule]],
    ]
    | None = None,
    constraint: ConstraintMap
    | AbstractDiscreteDirichletConstraint
    | FiniteElementLinearConstraint
    | None = None,
    dirichlet_values: ArrayLike | Callable[[Array], ArrayLike] | None = None,
    constraints: Mapping[
        str,
        ConstraintMap
        | AbstractDiscreteDirichletConstraint
        | FiniteElementLinearConstraint,
    ]
    | None = None,
    dirichlet_values_by_field: Mapping[str, ArrayLike | Callable[[Array], ArrayLike]]
    | None = None,
    execution_policy: FiniteElementExecutionPolicy | None = None,
) -> CompiledFiniteElementProblem:
    """Bind and compile one functional on a prepared local discretization."""
    form = finite_element_form_from_functional(
        functional,
        fields,
        regions,
        rules=rules,
    )
    return compile_finite_element_problem(
        form,
        discretization,
        constraint=constraint,
        dirichlet_values=dirichlet_values,
        constraints=constraints,
        dirichlet_values_by_field=dirichlet_values_by_field,
        execution_policy=execution_policy,
    )


__all__ = [
    "BoundaryLoadAction",
    "CellBilinearAction",
    "CellEnergyAction",
    "CellResidualAction",
    "CompiledFiniteElementProblem",
    "DiffusionAction",
    "TensorDiffusionAction",
    "ExteriorFacetAction",
    "FiniteElementAction",
    "FiniteElementExecutionContext",
    "FiniteElementExecutionPolicy",
    "FiniteElementForm",
    "InteriorFacetAction",
    "LocalFunctionalAction",
    "MassAction",
    "PairwiseVolumeFluxAction",
    "PreparedFiniteElementMass",
    "PreparedOperatorAction",
    "SIPGBoundaryCondition",
    "SIPGFacetAction",
    "SIPGPenaltyPolicy",
    "SourceAction",
    "coefficient",
    "compile_finite_element_functional",
    "compile_finite_element_problem",
    "finite_element_form_from_functional",
]
