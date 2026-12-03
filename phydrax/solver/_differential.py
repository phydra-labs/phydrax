#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from math import prod
from typing import Any, Literal, Protocol, runtime_checkable, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.axes as cx
from phydrax.typing import PyTree

from .._dtype_names import canonical_dtype
from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._iteration import IterationEvidence
from .._strict import StrictModule
from .._uncertainty import UncertaintySource, validate_uncertainty_source
from ..discretization import DiscretizationBundle, RealizedTemporalMesh
from ..linalg import AbstractLinearOperator, ArraySpace
from ..metrix import AbstractStateGeometry
from ..stochastic._wiener import WienerRealization
from ..typing import parse
from ._solution_validation import validate_solution_arrays
from ._temporal_method import TemporalSolveEvidence
from ._wiener_operator import WienerNoiseLayout


DifferentialInterpretation: TypeAlias = Literal["ito", "stratonovich"]
NoiseStructure: TypeAlias = Literal["additive", "commutative", "general"]
WienerCoefficientRepresentation: TypeAlias = Literal["dense", "diagonal", "operator"]
DifferentialVectorField: TypeAlias = Callable[[Array, PyTree, Any], PyTree]
WienerCoefficient: TypeAlias = Callable[[Array, Array, Any], Any]


class WienerTerm(StrictModule):
    """One named independent Wiener source in a differential problem."""

    name: str = eqx.field(static=True)
    coefficient: WienerCoefficient
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    structure: NoiseStructure = eqx.field(static=True)
    basis_id: str | None = eqx.field(static=True)
    representation: WienerCoefficientRepresentation = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        coefficient: WienerCoefficient,
        noise_shape: Sequence[int],
        /,
        *,
        structure: NoiseStructure = "general",
        basis_id: str | None = None,
        representation: WienerCoefficientRepresentation = "dense",
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("WienerTerm name must be a non-empty string.")
        if not callable(coefficient):
            raise TypeError("WienerTerm coefficient must be callable.")
        shape = tuple(noise_shape)
        if any(size <= 0 for size in shape):
            raise ValueError("WienerTerm noise dimensions must be positive.")
        structure = parse(structure, NoiseStructure, "structure")
        representation = parse(
            representation, WienerCoefficientRepresentation, "representation"
        )
        if basis_id is not None and (not isinstance(basis_id, str) or not basis_id):
            raise ValueError("WienerTerm basis_id must be non-empty or None.")
        self.name = name
        self.coefficient = coefficient
        self.noise_shape = shape
        self.structure = structure
        self.basis_id = basis_id
        self.representation = representation

    @property
    def noise_size(self) -> int:
        """Flattened control dimension contributed by this term."""
        return prod(self.noise_shape) if self.noise_shape else 1

    def coefficient_array(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: Any = None,
        /,
        *,
        output_shape: Sequence[int] | None = None,
    ) -> Array:
        """Evaluate a coefficient in its declared array representation."""
        if self.representation == "operator":
            raise ValueError(
                "An operator Wiener coefficient has no implicit array representation."
            )
        time_array = jnp.asarray(time)
        state_array = jnp.asarray(state)
        value_shape = (
            tuple(state_array.shape) if output_shape is None else tuple(output_shape)
        )
        expected_shape = (
            value_shape + self.noise_shape
            if self.representation == "dense"
            else value_shape
        )
        coefficient = jnp.asarray(self.coefficient(time_array, state_array, args))
        if tuple(coefficient.shape) != expected_shape:
            raise ValueError(
                f"WienerTerm {self.name!r} coefficient must return shape {expected_shape}; got {coefficient.shape}."
            )
        return coefficient

    def coefficient_operator(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: Any = None,
        /,
        *,
        output_shape: Sequence[int] | None = None,
    ) -> AbstractLinearOperator:
        """Evaluate and validate one explicitly operator-valued coefficient."""
        if self.representation != "operator":
            raise ValueError("coefficient_operator requires representation='operator'.")
        state_array = jnp.asarray(state)
        operator = self.coefficient(jnp.asarray(time), state_array, args)
        if not isinstance(operator, AbstractLinearOperator):
            raise TypeError(
                "Operator Wiener coefficients must return a Phydrax AbstractLinearOperator."
            )
        if operator.batch_shape != ():
            raise ValueError(
                "Operator Wiener coefficients must return an unbatched linear operator."
            )
        if not isinstance(operator.source, ArraySpace) or not isinstance(
            operator.target, ArraySpace
        ):
            raise TypeError(
                "Operator Wiener coefficients initially require array spaces."
            )
        if tuple(operator.source.shape) != self.noise_shape:
            raise ValueError(
                "Operator Wiener input structure must match the declared noise shape."
            )
        expected_output = (
            tuple(state_array.shape) if output_shape is None else tuple(output_shape)
        )
        if tuple(operator.target.shape) != expected_output:
            raise ValueError(
                "Operator Wiener output structure must match the declared tangent shape."
            )
        return operator

    def coefficient_matrix(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: Any = None,
        /,
        *,
        output_shape: Sequence[int] | None = None,
    ) -> Array:
        """Evaluate a declared dense coefficient as ``(state_size, noise_size)``."""
        if self.representation != "dense":
            raise ValueError(
                "A structured Wiener coefficient has no implicit dense matrix; "
                "use a backend with structured-operator support."
            )
        state_array = jnp.asarray(state)
        value_shape = (
            tuple(state_array.shape) if output_shape is None else tuple(output_shape)
        )
        coefficient = self.coefficient_array(
            time,
            state_array,
            args,
            output_shape=value_shape,
        )
        output_size = prod(value_shape) if value_shape else 1
        return coefficient.reshape((output_size, self.noise_size))


def _noise_identity(terms: tuple[WienerTerm, ...], /) -> str | None:
    if not terms or all(term.basis_id is None for term in terms):
        return None
    if len(terms) == 1:
        return terms[0].basis_id
    digest = hashlib.sha256()
    digest.update(b"phydrax-wiener-terms\0")
    for term in terms:
        digest.update(
            repr((term.name, term.noise_shape, term.structure, term.basis_id)).encode(
                "utf-8"
            )
        )
        digest.update(b"\0")
    return digest.hexdigest()


def _problem_identifier(
    value: str | None,
    drift: DifferentialVectorField,
    state: Any,
    terms: tuple[WienerTerm, ...],
    geometry_id: str | None,
    bundle_id: str | None,
    /,
) -> str:
    if value is not None:
        if not isinstance(value, str) or not value:
            raise ValueError("DifferentialProblem problem_id must be non-empty or None.")
        return value
    drift_type = type(drift)
    state_array = jnp.asarray(state) if eqx.is_array_like(state) else None
    state_payload = (
        {
            "state_shape": list(state_array.shape),
            "state_dtype": str(state_array.dtype),
        }
        if state_array is not None
        else {
            "state_structure": [
                {
                    "path": jax.tree_util.keystr(path) or "<root>",
                    "shape": list(jnp.asarray(leaf).shape),
                    "dtype": str(jnp.asarray(leaf).dtype),
                }
                for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]
            ]
        }
    )
    payload = {
        "kind": "differential-problem",
        "drift": f"{drift_type.__module__}.{drift_type.__qualname__}",
        **state_payload,
        "wiener_terms": [
            {
                "name": term.name,
                "noise_shape": list(term.noise_shape),
                "structure": term.structure,
                "basis_id": term.basis_id,
                "representation": term.representation,
            }
            for term in terms
        ],
        "geometry_id": geometry_id,
        "discretization_bundle_id": bundle_id,
    }
    return f"differential-problem:{canonical_fingerprint(payload)}"


def _solution_clock_dtype(times: Array, /) -> DTypeLike:
    """Real clock dtype of saved times: float32 times stay float32.

    Single-precision problems save float32 times; every other clock keeps the
    float64 time contract.
    """
    single = canonical_dtype(times.dtype) == jnp.dtype(jnp.float32)
    return jnp.float32 if single else jnp.float64


def _validate_problem_geometry(
    state: Any,
    state_is_array: bool,
    state_geometry: AbstractStateGeometry | None,
    /,
) -> tuple[Any, tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None]:
    if not state_is_array and state_geometry is not None:
        raise ValueError(
            "PyTree differential states require explicit real-coordinate maps rather than one array state_geometry."
        )
    point_shape = None if not state_is_array else tuple(state.shape)
    if state_geometry is None:
        return state, point_shape, point_shape, point_shape
    if not isinstance(state_geometry, AbstractStateGeometry):
        raise TypeError("state_geometry must be an AbstractStateGeometry or None.")
    membership = jnp.asarray(state_geometry.contains(state), dtype=jnp.bool_)
    if membership.shape != ():
        raise ValueError("State geometry contains() must return a scalar boolean.")
    checked_state = eqx.error_if(
        state,
        ~membership,
        "DifferentialProblem initial_state is outside state_geometry.",
    )
    if not state_geometry.supports_exact_differential:
        raise ValueError(
            "DifferentialProblem state_geometry must provide exact retraction differentials."
        )
    tangent_zero = jnp.asarray(
        state_geometry.project_tangent(checked_state, jnp.zeros_like(checked_state))
    )
    tangent_shape = tuple(tangent_zero.shape)
    local_zero = jnp.asarray(
        state_geometry.retraction_inverse_jvp(checked_state, checked_state, tangent_zero)
    )
    local_shape = tuple(local_zero.shape)
    retracted_zero = jnp.asarray(state_geometry.retract(checked_state, local_zero))
    if retracted_zero.shape != checked_state.shape:
        raise ValueError(
            "DifferentialProblem state_geometry retraction must return "
            f"point shape {checked_state.shape}; got {retracted_zero.shape}."
        )
    reconstructed_zero = jnp.asarray(
        state_geometry.retraction_jvp(
            checked_state,
            local_zero,
            jnp.zeros_like(local_zero),
        )
    )
    if reconstructed_zero.shape != tangent_shape:
        raise ValueError(
            "DifferentialProblem state_geometry differential must return "
            f"physical tangent shape {tangent_shape}; "
            f"got {reconstructed_zero.shape}."
        )
    return checked_state, point_shape, tangent_shape, local_shape


def _validate_single_wiener_term(
    term: WienerTerm,
    start: Array,
    state: Any,
    args: Any,
    point_shape: tuple[int, ...] | None,
    tangent_shape: tuple[int, ...] | None,
    state_is_complex: bool,
    /,
) -> None:
    if term.representation == "diagonal" and (
        tangent_shape != point_shape or term.noise_shape != point_shape
    ):
        raise ValueError(
            "Diagonal Wiener terms require equal point, tangent, and noise shapes."
        )
    if tangent_shape is None:
        raise RuntimeError("Prepared Wiener terms require an array tangent shape.")
    if term.representation == "operator":
        op = term.coefficient_operator(start, state, args, output_shape=tangent_shape)
        if (
            not state_is_complex
            and isinstance(op.target, ArraySpace)
            and jnp.issubdtype(op.target.dtype, jnp.complexfloating)
        ):
            raise TypeError(
                f"WienerTerm {term.name!r} cannot return complex diffusion for a real-valued state."
            )
        return
    coeff = term.coefficient_array(start, state, args, output_shape=tangent_shape)
    if not state_is_complex and jnp.iscomplexobj(coeff):
        raise TypeError(
            f"WienerTerm {term.name!r} cannot return complex diffusion for a real-valued state."
        )


def _validate_problem_wiener_terms(
    wiener_terms: Sequence[WienerTerm],
    state_is_array: bool,
    start: Array,
    state: Any,
    args: Any,
    point_shape: tuple[int, ...] | None,
    tangent_shape: tuple[int, ...] | None,
    /,
) -> tuple[
    tuple[WienerTerm, ...],
    frozendict[str, tuple[int, int]],
    tuple[int, ...],
    WienerNoiseLayout | None,
]:
    terms = tuple(wiener_terms)
    if not terms:
        return terms, frozendict(), (), None
    if any(not isinstance(term, WienerTerm) for term in terms):
        raise TypeError("wiener_terms must contain only WienerTerm objects.")
    names = tuple(term.name for term in terms)
    if len(set(names)) != len(names):
        raise ValueError("WienerTerm names must be unique within a problem.")
    if not state_is_array:
        raise ValueError(
            "PyTree DifferentialProblem stochastic terms require an explicit tree-valued noise layout."
        )
    offset = 0
    slices: dict[str, tuple[int, int]] = {}
    state_is_complex = any(
        jnp.iscomplexobj(leaf)
        for leaf in jax.tree_util.tree_leaves(state)
        if isinstance(leaf, (jax.Array, np.ndarray))
    )
    for term in terms:
        _validate_single_wiener_term(
            term, start, state, args, point_shape, tangent_shape, state_is_complex
        )
        slices[term.name] = (offset, offset + term.noise_size)
        offset += term.noise_size
    noise_layout = WienerNoiseLayout(
        tuple((term.name, term.noise_shape, term.basis_id) for term in terms)
    )
    return terms, frozendict(slices), (offset,), noise_layout


def _problem_time_bounds(t0: ArrayLike, t1: ArrayLike, /) -> tuple[Array, Array]:
    start_raw = jnp.asarray(t0)
    end_raw = jnp.asarray(t1)
    if jnp.iscomplexobj(start_raw) or jnp.iscomplexobj(end_raw):
        raise TypeError("DifferentialProblem t0 and t1 must be real-valued.")
    if start_raw.shape != () or end_raw.shape != ():
        raise ValueError("DifferentialProblem t0 and t1 must be scalar.")
    if not jnp.issubdtype(start_raw.dtype, jnp.floating):
        start_raw = start_raw.astype(jnp.float64)
    if not jnp.issubdtype(end_raw.dtype, jnp.floating):
        end_raw = end_raw.astype(jnp.float64)
    bound_dtype = np.result_type(start_raw.dtype, end_raw.dtype)
    return start_raw.astype(bound_dtype), end_raw.astype(bound_dtype)


class DifferentialProblem(StrictModule):
    """Finite-dimensional initial-value problem with named stochastic forcing."""

    drift: DifferentialVectorField
    initial_state: Any
    t0: Array
    t1: Array
    args: Any
    wiener_terms: tuple[WienerTerm, ...]
    wiener_term_slices: frozendict[str, tuple[int, int]] = eqx.field(static=True)
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    noise_id: str | None = eqx.field(static=True)
    noise_layout: WienerNoiseLayout | None
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    state_geometry_id: str | None = eqx.field(static=True)
    state_geometry: AbstractStateGeometry | None
    tangent_shape: tuple[int, ...] | None = eqx.field(static=True)
    local_shape: tuple[int, ...] | None = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    discretization_bundle: DiscretizationBundle | None
    discretization_bundle_id: str | None = eqx.field(static=True)

    def __init__(
        self,
        drift: DifferentialVectorField,
        initial_state: Any,
        /,
        *,
        t0: ArrayLike,
        t1: ArrayLike,
        args: Any = None,
        wiener_terms: Sequence[WienerTerm] = (),
        interpretation: DifferentialInterpretation = "ito",
        state_geometry: AbstractStateGeometry | None = None,
        discretization_bundle: DiscretizationBundle | None = None,
        problem_id: str | None = None,
    ) -> None:
        if not callable(drift):
            raise TypeError("DifferentialProblem drift must be callable.")
        start, end = _problem_time_bounds(t0, t1)
        start = eqx.error_if(
            start,
            ~(jnp.isfinite(start) & jnp.isfinite(end)),
            "DifferentialProblem time bounds must be finite.",
        )
        end = eqx.error_if(
            end,
            ~(end > start),
            "DifferentialProblem requires t1 > t0.",
        )
        interpretation = parse(
            interpretation, DifferentialInterpretation, "interpretation"
        )

        state_is_array = eqx.is_array_like(initial_state)
        state = (
            jnp.asarray(initial_state)
            if state_is_array
            else jax.tree.map(jnp.asarray, initial_state)
        )
        if not state_is_array and not jax.tree.leaves(state):
            raise ValueError("DifferentialProblem PyTree state must contain leaves.")
        state, point_shape, tangent_shape, local_shape = _validate_problem_geometry(
            state, state_is_array, state_geometry
        )
        terms, term_slices, noise_shape, noise_layout = _validate_problem_wiener_terms(
            wiener_terms,
            state_is_array,
            start,
            state,
            args,
            point_shape,
            tangent_shape,
        )

        if discretization_bundle is not None and not isinstance(
            discretization_bundle, DiscretizationBundle
        ):
            raise TypeError(
                "discretization_bundle must be a DiscretizationBundle or None."
            )
        geometry_id = None if state_geometry is None else state_geometry.geometry_id
        bundle_id = (
            None if discretization_bundle is None else discretization_bundle.bundle_id
        )
        self.drift = drift
        self.initial_state = state
        self.t0 = start
        self.t1 = end
        self.args = args
        self.wiener_terms = terms
        self.wiener_term_slices = term_slices
        self.noise_shape = noise_shape
        self.noise_layout = noise_layout
        self.noise_id = _noise_identity(terms)
        self.interpretation = interpretation
        self.state_geometry_id = geometry_id
        self.state_geometry = state_geometry
        self.tangent_shape = tangent_shape
        self.local_shape = local_shape
        self.discretization_bundle = discretization_bundle
        self.discretization_bundle_id = bundle_id
        self.problem_id = _problem_identifier(
            problem_id,
            drift,
            state,
            terms,
            geometry_id,
            bundle_id,
        )

    @property
    def stochastic(self) -> bool:
        return bool(self.wiener_terms)

    @property
    def additive_noise(self) -> bool:
        """Whether every stochastic term declares state-independent noise."""
        return self.stochastic and all(
            term.structure == "additive" for term in self.wiener_terms
        )


def _validated_differential_solution_state(
    times: ArrayLike,
    states: Any,
    valid: ArrayLike,
    terminal_time: ArrayLike,
    terminal_state: Any,
    sample_shape: Sequence[int],
    /,
) -> tuple[Array, Any, Array, tuple[int, ...], Array, Any, Array]:
    if eqx.is_array_like(states):
        clock = jnp.asarray(times)
        arrays = validate_solution_arrays(
            clock,
            states,
            valid,
            sample_shape=sample_shape,
            state_shape=None,
            time_layout="per_path",
            owner="DifferentialSolution",
            time_dtype=_solution_clock_dtype(clock),
        )
        samples = arrays.sample_shape
        times_array = arrays.times
        states_array = arrays.states
        valid_array = arrays.valid
        state_shape = arrays.state_shape
    else:
        if tuple(sample_shape):
            raise ValueError(
                "PyTree DifferentialSolution currently requires scalar sample shape."
            )
        times_array = jnp.asarray(times)
        valid_array = jnp.asarray(valid, dtype=jnp.bool_)
        if times_array.ndim != 1 or valid_array.shape != times_array.shape:
            raise ValueError("PyTree solution times/valid must share one rank-one shape.")
        states_array = jax.tree.map(jnp.asarray, states)
        if any(
            leaf.ndim < 1 or leaf.shape[0] != times_array.size
            for leaf in jax.tree.leaves(states_array)
        ):
            raise ValueError(
                "Every PyTree solution leaf must begin with the saved-time axis."
            )
        samples = ()
        state_shape = None
    terminal_time_array = jnp.asarray(terminal_time, dtype=times_array.dtype)
    if terminal_time_array.shape != samples:
        raise ValueError("DifferentialSolution terminal_time must have the sample shape.")
    if state_shape is not None:
        terminal_state_array = jnp.asarray(terminal_state)
        expected_terminal_shape = samples + state_shape
        if terminal_state_array.shape != expected_terminal_shape:
            raise ValueError(
                "DifferentialSolution terminal_state must have shape "
                f"{expected_terminal_shape}; got {terminal_state_array.shape}."
            )
        if terminal_state_array.dtype != states_array.dtype:
            raise TypeError(
                "DifferentialSolution terminal_state dtype must match states."
            )
        terminal_finite = jnp.all(
            jnp.isfinite(terminal_state_array),
            axis=tuple(range(len(samples), terminal_state_array.ndim)),
        )
    else:
        terminal_state_array = jax.tree.map(jnp.asarray, terminal_state)
        if jax.tree.structure(terminal_state_array) != jax.tree.structure(states_array):
            raise ValueError(
                "DifferentialSolution terminal_state must match the state PyTree."
            )
        terminal_finite_leaves = []
        for terminal_leaf, saved_leaf in zip(
            jax.tree.leaves(terminal_state_array),
            jax.tree.leaves(states_array),
            strict=True,
        ):
            if terminal_leaf.shape != saved_leaf.shape[1:]:
                raise ValueError(
                    "Each terminal_state leaf must omit the saved-time axis."
                )
            if terminal_leaf.dtype != saved_leaf.dtype:
                raise TypeError("Each terminal_state leaf dtype must match saved states.")
            terminal_finite_leaves.append(jnp.all(jnp.isfinite(terminal_leaf)))
        terminal_finite = jnp.all(jnp.stack(tuple(terminal_finite_leaves)))
    terminal_valid = jnp.isfinite(terminal_time_array) & terminal_finite
    return (
        times_array,
        states_array,
        valid_array,
        samples,
        terminal_time_array,
        terminal_state_array,
        terminal_valid,
    )


def _validate_solution_identities(
    solver_name: str,
    solver_id: str | None,
    resolved_method: str | None,
    state_geometry_id: str | None,
    problem_id: str | None,
    /,
) -> tuple[str, str]:
    if not isinstance(solver_name, str) or not solver_name:
        raise ValueError("DifferentialSolution solver_name must be non-empty.")
    resolved_solver_id = f"solver:{solver_name}" if solver_id is None else solver_id
    resolved_solver_method = solver_name if resolved_method is None else resolved_method
    if not isinstance(resolved_solver_id, str) or not resolved_solver_id:
        raise ValueError("DifferentialSolution solver_id must be non-empty.")
    if not isinstance(resolved_solver_method, str) or not resolved_solver_method:
        raise ValueError("DifferentialSolution resolved_method must be non-empty.")
    if state_geometry_id is not None and (
        not isinstance(state_geometry_id, str) or not state_geometry_id
    ):
        raise ValueError("state_geometry_id must be a non-empty string or None.")
    if problem_id is not None and (not isinstance(problem_id, str) or not problem_id):
        raise ValueError("problem_id must be non-empty or None.")
    return resolved_solver_id, resolved_solver_method


@runtime_checkable
class _EvaluableInterpolation(Protocol):
    def evaluate(self, *args: Any, **kwargs: Any) -> Any: ...


def _validate_solution_attachments(
    *,
    realization: WienerRealization | None,
    samples: tuple[int, ...],
    interpolation: Any | None,
    discretization_bundle: DiscretizationBundle | None,
    temporal_mesh: RealizedTemporalMesh | None,
    temporal_evidence: TemporalSolveEvidence | None,
    iteration_evidence: IterationEvidence | None,
) -> None:
    if realization is not None:
        if not isinstance(realization, WienerRealization):
            raise TypeError("realization must be a WienerRealization or None.")
        if realization.sample_shape != samples:
            raise ValueError(
                "DifferentialSolution realization sample_shape must match the "
                f"solution; got {realization.sample_shape} and {samples}."
            )
    if interpolation is not None and not (
        isinstance(interpolation, _EvaluableInterpolation)
        and callable(interpolation.evaluate)
    ):
        raise TypeError("DifferentialSolution interpolation must define evaluate().")
    if discretization_bundle is not None and not isinstance(
        discretization_bundle, DiscretizationBundle
    ):
        raise TypeError("discretization_bundle must be a DiscretizationBundle or None.")
    if temporal_mesh is not None:
        if not isinstance(temporal_mesh, RealizedTemporalMesh):
            raise TypeError("temporal_mesh must be a RealizedTemporalMesh or None.")
        if samples:
            raise ValueError(
                "Realized temporal meshes currently require scalar sample shape."
            )
    if temporal_evidence is not None and not isinstance(
        temporal_evidence, TemporalSolveEvidence
    ):
        raise TypeError("temporal_evidence must be TemporalSolveEvidence or None.")
    if iteration_evidence is not None and not isinstance(
        iteration_evidence, IterationEvidence
    ):
        raise TypeError("iteration_evidence must be IterationEvidence or None.")


def _validate_solution_metadata(
    *,
    solver_name: str,
    solver_id: str | None,
    resolved_method: str | None,
    state_geometry_id: str | None,
    realization: WienerRealization | None,
    samples: tuple[int, ...],
    interpolation: Any | None,
    discretization_bundle: DiscretizationBundle | None,
    temporal_mesh: RealizedTemporalMesh | None,
    temporal_evidence: TemporalSolveEvidence | None,
    problem_id: str | None,
    iteration_evidence: IterationEvidence | None,
) -> tuple[str, str]:
    ids = _validate_solution_identities(
        solver_name, solver_id, resolved_method, state_geometry_id, problem_id
    )
    _validate_solution_attachments(
        realization=realization,
        samples=samples,
        interpolation=interpolation,
        discretization_bundle=discretization_bundle,
        temporal_mesh=temporal_mesh,
        temporal_evidence=temporal_evidence,
        iteration_evidence=iteration_evidence,
    )
    return ids


class DifferentialSolution(StrictModule):
    """Requested history plus the exact backend terminal state and provenance."""

    times: Array
    states: Any
    valid: Array
    terminal_time: Array
    terminal_state: Any
    terminal_valid: Array
    sample_shape: tuple[int, ...]
    interpolation: Any | None
    backend_result: Any
    stats: frozendict[str, Any]
    event_mask: Any
    realization: WienerRealization | None
    discretization_bundle: DiscretizationBundle | None
    temporal_mesh: RealizedTemporalMesh | None
    backend_successful: Array
    event_terminated: Array
    temporal_evidence: TemporalSolveEvidence | None
    iteration_evidence: IterationEvidence | None
    wiener_term_slices: frozendict[str, tuple[int, int]] = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    state_geometry_id: str | None = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    problem_id: str | None = eqx.field(static=True)
    discretization_bundle_id: str | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        times: ArrayLike,
        states: Any,
        valid: ArrayLike,
        terminal_time: ArrayLike,
        terminal_state: Any,
        sample_shape: Sequence[int] = (),
        interpolation: Any | None = None,
        backend_result: Any,
        stats: dict[str, Any] | frozendict[str, Any],
        event_mask: Any = None,
        realization: WienerRealization | None = None,
        wiener_term_slices: dict[str, tuple[int, int]]
        | frozendict[str, tuple[int, int]]
        | None = None,
        solver_name: str,
        interpretation: DifferentialInterpretation,
        state_geometry_id: str | None = None,
        solver_id: str | None = None,
        resolved_method: str | None = None,
        discretization_bundle: DiscretizationBundle | None = None,
        temporal_mesh: RealizedTemporalMesh | None = None,
        backend_successful: ArrayLike = True,
        event_terminated: ArrayLike = False,
        temporal_evidence: TemporalSolveEvidence | None = None,
        problem_id: str | None = None,
        iteration_evidence: IterationEvidence | None = None,
    ) -> None:
        (
            times_array,
            states_array,
            valid_array,
            samples,
            terminal_time_array,
            terminal_state_array,
            terminal_valid,
        ) = _validated_differential_solution_state(
            times, states, valid, terminal_time, terminal_state, sample_shape
        )
        resolved_solver_id, resolved_solver_method = _validate_solution_metadata(
            solver_name=solver_name,
            solver_id=solver_id,
            resolved_method=resolved_method,
            state_geometry_id=state_geometry_id,
            realization=realization,
            samples=samples,
            interpolation=interpolation,
            discretization_bundle=discretization_bundle,
            temporal_mesh=temporal_mesh,
            temporal_evidence=temporal_evidence,
            problem_id=problem_id,
            iteration_evidence=iteration_evidence,
        )
        interpretation = parse(
            interpretation, DifferentialInterpretation, "interpretation"
        )
        backend_ok = jnp.asarray(backend_successful, dtype=jnp.bool_)
        event_stop = jnp.asarray(event_terminated, dtype=jnp.bool_)
        if backend_ok.shape not in ((), samples) or event_stop.shape not in ((), samples):
            raise ValueError(
                f"backend_successful and event_terminated must be scalar or have sample shape {samples}."
            )
        backend_ok = jnp.broadcast_to(backend_ok, samples)
        event_stop = jnp.broadcast_to(event_stop, samples)
        self.times = times_array
        self.states = states_array
        self.valid = valid_array
        self.sample_shape = samples
        self.interpolation = interpolation
        self.backend_result = backend_result
        self.terminal_time = terminal_time_array
        self.terminal_state = terminal_state_array
        self.terminal_valid = terminal_valid
        self.stats = frozendict(dict(stats))
        self.event_mask = event_mask
        self.realization = realization
        self.wiener_term_slices = frozendict(
            {} if wiener_term_slices is None else dict(wiener_term_slices)
        )
        self.solver_name = solver_name
        self.interpretation = interpretation
        self.state_geometry_id = state_geometry_id
        self.solver_id = resolved_solver_id
        self.resolved_method = resolved_solver_method
        self.discretization_bundle = discretization_bundle
        self.temporal_mesh = temporal_mesh
        self.backend_successful = backend_ok
        self.event_terminated = event_stop
        self.temporal_evidence = temporal_evidence
        self.problem_id = problem_id
        self.iteration_evidence = iteration_evidence
        self.discretization_bundle_id = (
            None if discretization_bundle is None else discretization_bundle.bundle_id
        )

    @property
    def num_times(self) -> int:
        return self.times.shape[-1]

    @property
    def successful(self) -> Array:
        """Whether the backend succeeded and every requested value is finite."""
        return self.backend_successful & jnp.all(self.valid, axis=-1)

    @property
    def terminal_successful(self) -> Array:
        """Whether the backend reached a finite terminal state, including events."""
        return self.backend_successful & self.terminal_valid

    @property
    def completed(self) -> Array:
        """Whether the solve succeeded without an intentional event termination."""
        return self.successful & ~self.event_terminated

    @property
    def has_dense_interpolation(self) -> bool:
        """Whether dense evaluation is available between saved times."""
        return self.interpolation is not None

    def evaluate(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> Any:
        """Evaluate dense output with shape sample_shape + query_shape + state_shape."""
        if self.interpolation is None:
            raise ValueError(
                "DifferentialSolution has no dense interpolation; "
                "call solve_differential or solve_differential_ensemble with dense=True."
            )
        return self.interpolation.evaluate(query_times, left=left)

    def to_stochastic_trajectory(
        self,
        /,
        *,
        initial_state: ArrayLike | None = None,
        initial_time: ArrayLike | None = None,
        realization_axes: Sequence[str] | None = None,
        state_axes: Sequence[str] = ("state",),
        case_id: str = "case:0",
        parameter_id: str | None = None,
        discretization_id: str | None = None,
        basis_id: str | None = None,
        approximation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Convert to an axis-explicit stochastic trajectory without flattening paths."""
        from ..stochastic._trajectory import StochasticTrajectory

        return StochasticTrajectory.from_solution(
            self,
            initial_state=initial_state,
            initial_time=initial_time,
            realization_axes=realization_axes,
            state_axes=state_axes,
            case_id=case_id,
            parameter_id=parameter_id,
            discretization_id=discretization_id,
            basis_id=basis_id,
            approximation_id=approximation_id,
            metadata=metadata,
        )

    def to_predictive(
        self,
        /,
        *,
        sample_dim: str = "__phydra_uq_process",
        time_dim: str = "t",
        state_dims: Sequence[str | None] | None = None,
        source: UncertaintySource = "process",
    ) -> Any:
        """Convert an ensemble trajectory to a coordinate-aware predictive field."""
        if len(self.sample_shape) != 1:
            raise ValueError(
                "DifferentialSolution.to_predictive requires one ensemble sample axis."
            )
        if not isinstance(sample_dim, str) or not sample_dim:
            raise ValueError("sample_dim must be a non-empty string.")
        if not isinstance(time_dim, str) or not time_dim or time_dim == sample_dim:
            raise ValueError("time_dim must be non-empty and distinct from sample_dim.")
        source_value = validate_uncertainty_source(source)
        state_ndim = self.states.ndim - 2
        if state_dims is None:
            resolved_state_dims = (None,) * state_ndim
        else:
            resolved_state_dims = tuple(state_dims)
            if len(resolved_state_dims) != state_ndim:
                raise ValueError(
                    f"state_dims must contain {state_ndim} entries; got {len(resolved_state_dims)}."
                )
        from ..uq._predictive import PredictiveField, SampleAxis

        samples = cx.AxisArray(
            self.states,
            dims=(sample_dim, time_dim) + resolved_state_dims,
        )
        sample_valid = cx.AxisArray(self.successful, dims=(sample_dim,))
        return PredictiveField(
            samples,
            (SampleAxis(sample_dim, source_value),),
            valid=sample_valid,
        )


__all__ = [
    "DifferentialInterpretation",
    "DifferentialProblem",
    "DifferentialSolution",
    "DifferentialVectorField",
    "NoiseStructure",
    "WienerCoefficientRepresentation",
    "WienerTerm",
]
