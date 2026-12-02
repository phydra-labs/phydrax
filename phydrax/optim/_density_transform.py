#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import dataclasses
from math import isfinite, sqrt
from typing import final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from scipy.spatial import cKDTree

from .._dtype_names import inexact_result_type
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    AbstractPreconditionerBuilder,
    DifferentiationPolicy,
    JacobiPreconditionerBuilder,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    OperatorProperties,
    PCG,
    PreconditioningPolicy,
    prepare as prepare_linear_solve,
    PreparedLinearSolve,
    solve as solve_linear_system,
    TolerancePolicy,
)
from ..sparse import EdgeRelation, SparseCoordinateOperator, SparseLinearMap
from ..typing import checked


if TYPE_CHECKING:
    from ..discretization.fem import FiniteElementDiscretization


_DEFAULT_MAXIMUM_CONNECTIONS = 5_000_000


def _unit_interval_array(name: str, value: ArrayLike, /) -> np.ndarray:
    array = np.asarray(value)
    if not (
        np.issubdtype(array.dtype, np.number)
        and not np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must be real-valued.")
    array = np.asarray(array, dtype=np.float64)
    if np.any(~np.isfinite(array)) or np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{name} must be finite and lie in [0, 1].")
    return array


def _validate_mask_and_fixed(
    sample_count: int,
    design_mask: ArrayLike,
    fixed_density: ArrayLike | None,
    fixed_dtype: np.dtype,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    mask_value = np.asarray(design_mask)
    if mask_value.dtype != np.dtype(np.bool_):
        raise TypeError("design_mask must have boolean dtype.")
    mask = np.asarray(mask_value, dtype=np.bool_)
    if mask.shape != (sample_count,):
        raise ValueError(
            f"design_mask must have shape ({sample_count},); got {mask.shape}."
        )
    if fixed_density is None:
        fixed = np.zeros((sample_count,), dtype=fixed_dtype)
    else:
        fixed = _unit_interval_array("fixed_density", fixed_density).astype(
            fixed_dtype, copy=False
        )
        if fixed.shape != (sample_count,):
            raise ValueError(
                f"fixed_density must have shape ({sample_count},); got {fixed.shape}."
            )
    return mask, fixed


def _default_helmholtz_linear_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        PCG(),
        tolerance=TolerancePolicy(relative=1.0e-10, absolute=1.0e-12),
        preconditioning=PreconditioningPolicy(JacobiPreconditionerBuilder()),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(
            relative_tolerance=1.0e-10,
            absolute_tolerance=1.0e-12,
        ),
    )


def _canonical_policy_value(value: object, /) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, AbstractLinearOperator):
        return {"operator_id": value.operator_id}
    if isinstance(value, AbstractPreconditioner):
        return {"preconditioner_id": value.preconditioner_id}
    if isinstance(value, AbstractPreconditionerBuilder):
        return {"builder_id": value.builder_id}
    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        return array_tree_fingerprint(value)
    if isinstance(value, (tuple, list)):
        return [_canonical_policy_value(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                field.name: _canonical_policy_value(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    return repr(value)


def _preconditioning_identity(
    preconditioning: PreconditioningPolicy | None, /
) -> dict[str, object] | None:
    if preconditioning is None:
        return None
    return {
        "preconditioner": (
            None
            if preconditioning.preconditioner is None
            else preconditioning.preconditioner.preconditioner_id
        ),
        "builder": (
            None
            if preconditioning.builder is None
            else preconditioning.builder.builder_id
        ),
        "setup_operator": (
            None
            if preconditioning.setup_operator is None
            else preconditioning.setup_operator.operator_id
        ),
        "side": preconditioning.side,
        "refresh_policy": preconditioning.refresh_policy,
    }


def _linear_policy_identity(policy: LinearSolvePolicy, /) -> dict[str, object]:
    ds = policy.derivative_solve
    prec = policy.precision
    rec = policy.recycling
    return {
        "method": {
            "name": policy.method.name,
            "parameters": _canonical_policy_value(policy.method),
        },
        "tolerance": {
            "relative": policy.tolerance.relative,
            "absolute": policy.tolerance.absolute,
            "max_steps": policy.tolerance.max_steps,
        },
        "rank": {
            "relative_cutoff": policy.rank.relative_cutoff,
            "absolute_cutoff": policy.rank.absolute_cutoff,
            "require_full_rank": policy.rank.require_full_rank,
        },
        "materialization": {
            "max_entries": policy.materialization.max_entries,
            "max_bytes": policy.materialization.max_bytes,
            "max_workspace_bytes": policy.materialization.max_workspace_bytes,
        },
        "preconditioning": _preconditioning_identity(policy.preconditioning),
        "recycling": (
            None
            if rec is None
            else {
                "capacity": rec.capacity,
                "extraction": rec.extraction,
                "refresh": rec.refresh,
            }
        ),
        "differentiation": policy.differentiation.mode,
        "derivative_solve": {
            "relative_tolerance": ds.relative_tolerance,
            "absolute_tolerance": ds.absolute_tolerance,
            "maximum_steps": ds.maximum_steps,
            "nullspace_tolerance": ds.nullspace_tolerance,
            "stability_lower_bound": (
                None
                if ds.stability_lower_bound is None
                else ds.stability_lower_bound.certificate_id
            ),
            "require_nullspace": ds.require_nullspace,
            "route": ds.route,
        },
        "failure": policy.failure.mode,
        "resources": {
            "factorization_bytes": policy.resources.factorization_bytes,
            "workspace_bytes": policy.resources.workspace_bytes,
            "krylov_basis_bytes": policy.resources.krylov_basis_bytes,
            "preconditioner_bytes": policy.resources.preconditioner_bytes,
            "recycling_state_bytes": policy.resources.recycling_state_bytes,
        },
        "precision": (
            None
            if prec is None
            else {
                "operator_dtype": prec.operator_dtype,
                "factorization_dtype": prec.factorization_dtype,
                "preconditioner_dtype": prec.preconditioner_dtype,
                "krylov_dtype": prec.krylov_dtype,
                "residual_dtype": prec.residual_dtype,
                "accumulation_dtype": prec.accumulation_dtype,
                "maximum_refinement_steps": prec.maximum_refinement_steps,
                "condition_limit": prec.condition_limit,
            }
        ),
        "require_device_binding": policy.require_device_binding,
    }


def _spd_construction_properties() -> OperatorProperties:
    return OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        positive_semidefinite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )


def _helmholtz_mass_operator(
    discretization: FiniteElementDiscretization,
    field_name: str,
    /,
) -> SparseCoordinateOperator:
    from ..equations import (
        compile_finite_element_problem,
        FiniteElementForm,
        MassAction,
    )

    mass_form = FiniteElementForm(
        f"helmholtz-density-filter-mass:{field_name}",
        field_name,
        (MassAction(field_name, 1.0),),
    )
    compiled = compile_finite_element_problem(mass_form, discretization)
    assembled = compiled.prepare_sparse_assembly().operator
    if not isinstance(assembled, SparseCoordinateOperator):
        raise TypeError("Helmholtz mass assembly must produce SparseCoordinateOperator.")
    return SparseCoordinateOperator(
        assembled.relation,
        assembled.coefficients,
        source=assembled.source,
        target=assembled.target,
        properties=_spd_construction_properties(),
        operator_id=canonical_fingerprint(
            {
                "kind": "helmholtz-density-filter-mass",
                "discretization": discretization.prepared_id,
                "field_name": field_name,
            }
        ),
    )


def _helmholtz_system_operator(
    discretization: FiniteElementDiscretization,
    field_name: str,
    r_squared: float,
    /,
) -> SparseCoordinateOperator:
    from ..equations import (
        compile_finite_element_problem,
        DiffusionAction,
        FiniteElementForm,
        MassAction,
    )

    helmholtz_form = FiniteElementForm(
        f"helmholtz-density-filter:{field_name}",
        field_name,
        (
            DiffusionAction(field_name, r_squared),
            MassAction(field_name, 1.0),
        ),
    )
    compiled = compile_finite_element_problem(helmholtz_form, discretization)
    assembled = compiled.prepare_sparse_assembly().operator
    if not isinstance(assembled, SparseCoordinateOperator):
        raise TypeError(
            "Helmholtz operator assembly must produce SparseCoordinateOperator."
        )
    return SparseCoordinateOperator(
        assembled.relation,
        assembled.coefficients,
        source=assembled.source,
        target=assembled.target,
        properties=_spd_construction_properties(),
        operator_id=canonical_fingerprint(
            {
                "kind": "helmholtz-density-filter-operator",
                "discretization": discretization.prepared_id,
                "field_name": field_name,
                "r_squared": r_squared,
            }
        ),
    )


class AbstractDensityFilterPlan(StrictModule, NonTrainableState):
    """Abstract plan for a differentiable spatial density filter."""

    __strict_abstract__ = True

    measures: eqx.AbstractVar[Array]
    design_mask: eqx.AbstractVar[Array]
    fixed_density: eqx.AbstractVar[Array]

    @property
    @abc.abstractmethod
    def filter_id(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def prepare(self, /) -> AbstractPreparedDensityFilter:
        raise NotImplementedError


class AbstractPreparedDensityFilter(StrictModule, NonTrainableState):
    """Abstract prepared differentiable spatial density filter."""

    __strict_abstract__ = True

    if TYPE_CHECKING:

        @property
        def plan(self) -> AbstractDensityFilterPlan: ...
    else:
        plan: eqx.AbstractVar[AbstractDensityFilterPlan]

    @abc.abstractmethod
    def apply(self, density: ArrayLike, /) -> Array:
        raise NotImplementedError


@final
class ConicDensityFilterPlan(AbstractDensityFilterPlan):
    """A sparse conic filter over physical sample coordinates.

    ``design_mask`` partitions the samples into design and fixed regions. Filter rows
    see both regions, while values outside the design region are always supplied by
    ``fixed_density`` and remain fixed in the result. Omitting ``fixed_density``
    explicitly selects fixed void (zero density) outside the design region.

    Positive ``measures`` account for nonuniform physical sample volumes. The weight
    from source ``j`` to target ``i`` is
    ``measure[j] * max(radius - distance(i, j), 0)``, normalized by the exact target
    row sum. A zero radius is the identity transform on the design region.
    """

    coordinates: Array
    measures: Array
    design_mask: Array
    fixed_density: Array
    radius: float = eqx.field(static=True)
    maximum_connections: int = eqx.field(static=True)

    def __init__(
        self,
        coordinates: ArrayLike,
        radius: float,
        design_mask: ArrayLike,
        fixed_density: ArrayLike | None = None,
        measures: ArrayLike | None = None,
        /,
        *,
        maximum_connections: int = _DEFAULT_MAXIMUM_CONNECTIONS,
    ) -> None:
        points_value = np.asarray(coordinates)
        if not (
            np.issubdtype(points_value.dtype, np.number)
            and not np.issubdtype(points_value.dtype, np.complexfloating)
        ):
            raise TypeError("coordinates must be real-valued.")
        points = np.asarray(points_value, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] == 0:
            raise ValueError("coordinates must have shape (sample_count, dimension).")
        if np.any(~np.isfinite(points)):
            raise ValueError("coordinates must be finite.")

        radius_ = float(radius)
        if not isfinite(radius_) or radius_ < 0.0:
            raise ValueError("radius must be finite and non-negative.")

        sample_count = points.shape[0]
        mask, fixed = _validate_mask_and_fixed(
            sample_count, design_mask, fixed_density, np.dtype(np.float64)
        )

        if measures is None:
            volumes = np.ones((sample_count,), dtype=np.float64)
        else:
            measures_value = np.asarray(measures)
            if not (
                np.issubdtype(measures_value.dtype, np.number)
                and not np.issubdtype(measures_value.dtype, np.complexfloating)
            ):
                raise TypeError("measures must be real-valued.")
            volumes = np.asarray(measures_value, dtype=np.float64)
            if volumes.shape != (sample_count,):
                raise ValueError(
                    f"measures must have shape ({sample_count},); got {volumes.shape}."
                )
            if np.any(~np.isfinite(volumes)) or np.any(volumes <= 0.0):
                raise ValueError("measures must be finite and strictly positive.")

        if isinstance(maximum_connections, bool):
            raise TypeError("maximum_connections must be an integer.")
        connection_limit = int(maximum_connections)
        if connection_limit != maximum_connections or connection_limit <= 0:
            raise ValueError("maximum_connections must be a positive integer.")

        self.coordinates = jnp.asarray(points)
        self.measures = jnp.asarray(volumes)
        self.design_mask = jnp.asarray(mask)
        self.fixed_density = jnp.asarray(fixed)
        self.radius = radius_
        self.maximum_connections = connection_limit

    @property
    def filter_id(self) -> str:
        return canonical_fingerprint(
            {
                "kind": "conic-density-filter",
                "coordinates": array_tree_fingerprint(self.coordinates),
                "measures": array_tree_fingerprint(self.measures),
                "design_mask": array_tree_fingerprint(self.design_mask),
                "fixed_density": array_tree_fingerprint(self.fixed_density),
                "radius": self.radius,
            }
        )

    def prepare(self, /) -> PreparedConicDensityFilter:
        """Materialize the bounded sparse physical-radius operator."""
        return PreparedConicDensityFilter(self)


@final
class PreparedConicDensityFilter(AbstractPreparedDensityFilter):
    """Prepared sparse conic operator with explicit fixed-region context."""

    plan: ConicDensityFilterPlan
    operator: SparseLinearMap

    @checked
    def __init__(self, plan: ConicDensityFilterPlan, /) -> None:
        points = np.asarray(plan.coordinates, dtype=np.float64)
        measures = np.asarray(plan.measures, dtype=np.float64)
        sample_count = points.shape[0]

        if plan.radius == 0.0:
            candidate_count = sample_count
            if candidate_count > plan.maximum_connections:
                raise ValueError(
                    "The zero-radius identity requires "
                    f"{candidate_count} connections, exceeding maximum_connections="
                    f"{plan.maximum_connections}."
                )
            sources = np.arange(sample_count, dtype=np.int32)
            targets = np.arange(sample_count, dtype=np.int32)
            coefficients = np.ones((sample_count,), dtype=np.float64)
        else:
            tree = cKDTree(points)
            counts = np.asarray(
                tree.query_ball_point(points, plan.radius, return_length=True),
                dtype=np.int64,
            )
            candidate_count = int(np.sum(counts, dtype=np.int64))
            if candidate_count > plan.maximum_connections:
                raise ValueError(
                    "The physical-radius search requires at most "
                    f"{candidate_count} candidate connections, exceeding "
                    f"maximum_connections={plan.maximum_connections}."
                )

            sources_buffer = np.empty((candidate_count,), dtype=np.int32)
            targets_buffer = np.empty((candidate_count,), dtype=np.int32)
            weights_buffer = np.empty((candidate_count,), dtype=np.float64)
            row_sums = np.zeros((sample_count,), dtype=np.float64)
            route_count = 0
            neighborhoods = tree.query_ball_point(points, plan.radius)
            for target, neighbors in enumerate(neighborhoods):
                for source in sorted(int(index) for index in neighbors):
                    distance = float(np.linalg.norm(points[target] - points[source]))
                    weight = (plan.radius - distance) * measures[source]
                    if weight > 0.0:
                        if not isfinite(weight):
                            raise ValueError(
                                "Conic weights must remain finite; rescale the physical "
                                "coordinates, radius, or measures."
                            )
                        sources_buffer[route_count] = source
                        targets_buffer[route_count] = target
                        weights_buffer[route_count] = weight
                        row_sums[target] += weight
                        route_count += 1

            if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0.0):
                raise ValueError(
                    "Every conic-filter row must have finite positive support."
                )
            sources = sources_buffer[:route_count]
            targets = targets_buffer[:route_count]
            coefficients = weights_buffer[:route_count] / row_sums[targets]

        relation = EdgeRelation(
            sources,
            targets,
            source_size=sample_count,
            target_size=sample_count,
        )
        self.plan = plan
        self.operator = SparseLinearMap(relation, coefficients)

    def apply(self, density: ArrayLike, /) -> Array:
        """Filter design values while ignoring and restoring fixed-region inputs."""
        value = jnp.asarray(density)
        expected_shape = self.operator.input_shape
        if value.shape != expected_shape:
            raise ValueError(
                f"density must have shape {expected_shape}; got {value.shape}."
            )
        invalid_design = self.plan.design_mask & (
            ~jnp.isfinite(value) | (value < 0.0) | (value > 1.0)
        )
        value = eqx.error_if(
            value,
            jnp.any(invalid_design),
            "Design density must be finite and lie in [0, 1].",
        )
        contextual_density = jnp.where(
            self.plan.design_mask, value, self.plan.fixed_density
        )
        filtered = self.operator.mv(contextual_density)
        return jnp.where(self.plan.design_mask, filtered, self.plan.fixed_density)


@final
class HelmholtzDensityFilterPlan(AbstractDensityFilterPlan):
    """Homogeneous-Neumann Helmholtz PDE density filter on one scalar FE field.

    Uses the Lazarov--Sigmund (2011) physical feature-radius convention
    ``helmholtz_length = radius / (2 * sqrt(3))`` so that
    ``(r^2 K + M) rho_tilde = M rho`` matches the conic physical length scale while
    respecting domain topology and never bleeding across exterior gaps or cavities.
    """

    discretization: FiniteElementDiscretization
    measures: Array
    design_mask: Array
    fixed_density: Array
    linear_policy: LinearSolvePolicy
    field_name: str = eqx.field(static=True)
    radius: float = eqx.field(static=True)
    helmholtz_length: float = eqx.field(static=True)
    _filter_id: str = eqx.field(static=True)

    def __init__(
        self,
        discretization: FiniteElementDiscretization,
        field_name: str,
        radius: float,
        design_mask: ArrayLike,
        fixed_density: ArrayLike | None = None,
        /,
        *,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        from ..discretization.fem import FiniteElementDiscretization

        if not isinstance(discretization, FiniteElementDiscretization):
            raise TypeError("discretization must be a FiniteElementDiscretization.")
        if not isinstance(field_name, str):
            raise TypeError("field_name must be a string.")
        if not field_name:
            raise ValueError("field_name must be non-empty.")
        field_names = tuple(
            field_space.name for field_space in discretization.field_spaces
        )
        try:
            field_index = field_names.index(field_name)
        except ValueError as exc:
            raise ValueError(
                f"Unknown finite-element field {field_name!r}; "
                f"available fields are {field_names!r}."
            ) from exc
        dof_map = discretization.dof_maps[field_index]
        if dof_map.component_shape != ():
            raise ValueError(
                "HelmholtzDensityFilterPlan requires a scalar finite-element field."
            )
        if isinstance(radius, bool):
            raise TypeError("radius must be a real number, not bool.")
        radius_ = float(radius)
        if not isfinite(radius_) or radius_ < 0.0:
            raise ValueError("radius must be finite and non-negative.")

        policy = (
            _default_helmholtz_linear_policy() if linear_policy is None else linear_policy
        )
        if not isinstance(policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be LinearSolvePolicy or None.")
        if policy.differentiation.mode != "mathematical":
            raise ValueError(
                "HelmholtzDensityFilterPlan requires DifferentiationPolicy('mathematical')."
            )

        sample_count = dof_map.global_dof_count
        coeff_dtype = np.dtype(discretization.coefficient_dtype)
        mask, fixed = _validate_mask_and_fixed(
            sample_count, design_mask, fixed_density, coeff_dtype
        )

        mass_operator = _helmholtz_mass_operator(discretization, field_name)
        ones = jnp.ones((sample_count,), dtype=coeff_dtype)
        lumped_mass = mass_operator.mv(ones)
        volumes = np.asarray(lumped_mass, dtype=np.float64)
        if (
            volumes.shape != (sample_count,)
            or np.any(~np.isfinite(volumes))
            or np.any(volumes <= 0.0)
        ):
            raise ValueError(
                "Helmholtz density filter requires finite strictly positive nodal mass measures."
            )

        self.discretization = discretization
        self.measures = jnp.asarray(lumped_mass)
        self.design_mask = jnp.asarray(mask)
        self.fixed_density = jnp.asarray(fixed)
        self.linear_policy = policy
        self.field_name = field_name
        self.radius = radius_
        self.helmholtz_length = radius_ / (2.0 * sqrt(3.0))
        self._filter_id = canonical_fingerprint(
            {
                "kind": "helmholtz-density-filter",
                "discretization": discretization.prepared_id,
                "field_name": field_name,
                "radius": radius_,
                "linear_policy": _linear_policy_identity(policy),
                "measures": array_tree_fingerprint(self.measures),
                "design_mask": array_tree_fingerprint(self.design_mask),
                "fixed_density": array_tree_fingerprint(self.fixed_density),
            }
        )

    @property
    def filter_id(self) -> str:
        return self._filter_id

    def prepare(self, /) -> PreparedHelmholtzDensityFilter:
        """Assemble the SPD Helmholtz and mass operators and prepare the linear solve."""
        return PreparedHelmholtzDensityFilter(self)


@final
class PreparedHelmholtzDensityFilter(AbstractPreparedDensityFilter):
    """Prepared homogeneous-Neumann Helmholtz PDE filter with reusable SPD solve."""

    plan: HelmholtzDensityFilterPlan
    mass_operator: AbstractLinearOperator
    prepared_solve: PreparedLinearSolve | None

    @checked
    def __init__(self, plan: HelmholtzDensityFilterPlan, /) -> None:
        mass_operator = _helmholtz_mass_operator(plan.discretization, plan.field_name)
        if plan.radius == 0.0:
            prepared_solve = None
        else:
            r_squared = plan.helmholtz_length**2
            helmholtz_operator = _helmholtz_system_operator(
                plan.discretization, plan.field_name, r_squared
            )
            prepared_solve = prepare_linear_solve(
                LinearSystem(helmholtz_operator),
                plan.linear_policy,
            )
        self.plan = plan
        self.mass_operator = mass_operator
        self.prepared_solve = prepared_solve

    def apply(self, density: ArrayLike, /) -> Array:
        """Solve ``(r^2 K + M) rho_tilde = M rho`` while preserving fixed regions."""
        value = jnp.asarray(density)
        if jnp.issubdtype(value.dtype, jnp.complexfloating) or not (
            jnp.issubdtype(value.dtype, jnp.floating)
            or jnp.issubdtype(value.dtype, jnp.integer)
        ):
            raise TypeError("density must be real-valued.")
        expected_shape = self.plan.design_mask.shape
        if value.shape != expected_shape:
            raise ValueError(
                f"density must have shape {expected_shape}; got {value.shape}."
            )
        invalid_design = self.plan.design_mask & (
            ~jnp.isfinite(value) | (value < 0.0) | (value > 1.0)
        )
        value = eqx.error_if(
            value,
            jnp.any(invalid_design),
            "Design density must be finite and lie in [0, 1].",
        )
        target_dtype = self.plan.fixed_density.dtype
        contextual_density = jnp.where(
            self.plan.design_mask,
            value.astype(target_dtype),
            self.plan.fixed_density,
        )
        if self.prepared_solve is None:
            filtered = contextual_density
        else:
            rhs = self.mass_operator.mv(contextual_density)
            solve_result = solve_linear_system(self.prepared_solve, rhs)
            filtered = eqx.error_if(
                solve_result.value,
                ~jnp.all(jnp.isfinite(solve_result.value))
                | ~solve_result.diagnostics.converged,
                "Helmholtz density filter linear solve did not converge.",
            )
        return jnp.where(self.plan.design_mask, filtered, self.plan.fixed_density)


@final
class TanhDensityProjectionPlan(StrictModule, NonTrainableState):
    """A monotone finite-beta tanh projection with dynamic scalar parameters."""

    eta: Array

    def __init__(self, eta: ArrayLike, /) -> None:
        eta_value = np.asarray(eta)
        if eta_value.shape != ():
            raise ValueError("eta must be a scalar array.")
        if not (
            np.issubdtype(eta_value.dtype, np.number)
            and not np.issubdtype(eta_value.dtype, np.complexfloating)
        ):
            raise TypeError("eta must be real-valued.")
        eta_ = float(eta_value)
        if not isfinite(eta_) or not 0.0 < eta_ < 1.0:
            raise ValueError("eta must be finite and lie strictly between zero and one.")
        self.eta = jnp.asarray(eta_, dtype=jnp.float64)

    def apply(self, filtered_density: ArrayLike, beta: ArrayLike, /) -> Array:
        """Project a density in [0, 1] using a finite positive dynamic ``beta``."""
        value = jnp.asarray(filtered_density)
        value = eqx.error_if(
            value,
            jnp.any(~jnp.isfinite(value) | (value < 0.0) | (value > 1.0)),
            "Filtered density must be finite and lie in [0, 1].",
        )
        dtype = jnp.result_type(value, self.eta)
        beta_ = jnp.asarray(beta, dtype=dtype)
        if beta_.shape != ():
            raise ValueError("beta must be a scalar array.")
        beta_ = eqx.error_if(
            beta_,
            ~jnp.isfinite(beta_) | (beta_ <= 0.0),
            "beta must be finite and strictly positive.",
        )
        eta = self.eta.astype(dtype)
        lower = jnp.tanh(beta_ * eta)
        numerator = lower + jnp.tanh(beta_ * (value - eta))
        denominator = lower + jnp.tanh(beta_ * (1.0 - eta))
        return numerator / denominator


@final
class DensityTransformPlan(StrictModule, NonTrainableState):
    """Compose one spatial density filter and one differentiable density projection."""

    filter: AbstractDensityFilterPlan
    projection: TanhDensityProjectionPlan

    @checked
    def __init__(
        self,
        filter: AbstractDensityFilterPlan,
        projection: TanhDensityProjectionPlan,
        /,
    ) -> None:
        self.filter = filter
        self.projection = projection

    def prepare(self, /) -> PreparedDensityTransform:
        """Prepare the filtering stage for repeated differentiable application."""
        return PreparedDensityTransform(self, self.filter.prepare())


@final
class PreparedDensityTransform(StrictModule, NonTrainableState):
    """Prepared filter-project chain with dynamic beta continuation."""

    plan: DensityTransformPlan
    filter: AbstractPreparedDensityFilter

    @checked
    def __init__(
        self,
        plan: DensityTransformPlan,
        filter: AbstractPreparedDensityFilter,
        /,
    ) -> None:
        if filter.plan is not plan.filter:
            raise ValueError("Prepared filter and density-transform plan must match.")
        self.plan = plan
        self.filter = filter

    def apply(self, density: ArrayLike, beta: ArrayLike, /) -> Array:
        """Return physical density while preserving fixed values exactly."""
        filtered = self.filter.apply(density)
        if isinstance(self.filter, PreparedHelmholtzDensityFilter):
            # Consistent-mass Helmholtz solves can exhibit small discrete Gibbs
            # or Krylov overshoot near 0/1 bounds; clamp before unit-interval projection.
            zero = jnp.asarray(0.0, dtype=filtered.dtype)
            one = jnp.asarray(1.0, dtype=filtered.dtype)
            filtered = jnp.clip(filtered, zero, one)
        projected = self.plan.projection.apply(filtered, beta)
        filter_plan = self.plan.filter
        return jnp.where(filter_plan.design_mask, projected, filter_plan.fixed_density)


def threshold_density(density: ArrayLike, eta: ArrayLike = 0.5, /) -> Array:
    """Return a hard binary density with no surrogate derivative.

    Values equal to ``eta`` are classified as solid. This operation is deliberately
    separate from :class:`TanhDensityProjectionPlan` and stops all reverse-mode
    sensitivity through the threshold.
    """
    value = jnp.asarray(density)
    value = eqx.error_if(
        value,
        jnp.any(~jnp.isfinite(value) | (value < 0.0) | (value > 1.0)),
        "Density must be finite and lie in [0, 1].",
    )
    cutoff = jnp.asarray(eta, dtype=inexact_result_type(value))
    if cutoff.shape != ():
        raise ValueError("eta must be a scalar array.")
    cutoff = eqx.error_if(
        cutoff,
        ~jnp.isfinite(cutoff) | (cutoff < 0.0) | (cutoff > 1.0),
        "eta must be finite and lie in [0, 1].",
    )
    binary = jnp.where(value >= cutoff, jnp.ones_like(value), jnp.zeros_like(value))
    return jax.lax.stop_gradient(binary)


__all__ = [
    "AbstractDensityFilterPlan",
    "AbstractPreparedDensityFilter",
    "ConicDensityFilterPlan",
    "DensityTransformPlan",
    "HelmholtzDensityFilterPlan",
    "PreparedConicDensityFilter",
    "PreparedDensityTransform",
    "PreparedHelmholtzDensityFilter",
    "TanhDensityProjectionPlan",
    "threshold_density",
]
