#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Dual-field implicit shape and hidden-phi void-nucleating topology optimization.

Combines signed-distance boundary evolution with an isotropically filtered hidden
interior density probe through a single-adjoint straight-through coupling:

- ``"boundary_shape"`` evolves only the implicit zero-level-set narrow band.
- ``"hidden_phi_topology"`` probes interior void nucleation everywhere inside the
  solid domain using ``density_filter`` while evaluating forward physics on the
  crisp SDF indicator.
- ``"coupled_shape_topology"`` extracts both exact master-space SDF boundary
  sensitivities (pulled back via ``ConstraintMap.pullback_dual`` when constrained)
  and isotropically filtered interior nucleation sensitivities in one adjoint solve.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
    real_number_array,
)
from ...discretization.amr._forest_transfer import ForestFieldTransition
from ...discretization.fem._unfitted_diagnostics import (
    SupportRigidModeEvidence,
    UnfittedResolutionEvidence,
)
from ...geometry.implicit._reinitialization import (
    audit_surface_distance_trust,
    ImplicitBoundaryPatchBlend,
    SDFReinitializationEvidence,
    SurfaceDistanceTrustPolicy,
)
from ...geometry.simplicial import SegmentBVH, TriangleBVH, TriangleMesh
from ...linalg import ConstraintMap, LinearSolvePolicy, LinearSolveStatus
from ...optim import (
    AbstractPreparedDensityFilter,
    AbstractStateSolver,
    AdjointAcceptanceEvidence,
    Bounds,
    OptimizationStatus,
    prepare_state_design_linearization,
    state_design_response_vjp,
    StateAcceptanceEvidence,
    StateAcceptancePolicy,
    StateDesignConstraint,
    StateDesignProblem,
)
from ...typing import checked, parse
from ._topology_design import Aggregation, LoadCase, MaterialInterpolation
from ._topology_state import certify_state_adjoint, StateAdjointEvidence


type ImplicitDesignMode = Literal[
    "boundary_shape",
    "hidden_phi_topology",
    "coupled_shape_topology",
]


_BISECTION_STEPS = 24
_MU_UPPER_BOUND = 1.0e4


def _uses_sdf_sensitivity(mode: ImplicitDesignMode, /) -> bool:
    match mode:
        case "boundary_shape" | "coupled_shape_topology":
            return True
        case "hidden_phi_topology":
            return False
        case _:
            assert_never(mode)


def _uses_hidden_phi(mode: ImplicitDesignMode, /) -> bool:
    match mode:
        case "boundary_shape":
            return False
        case "hidden_phi_topology" | "coupled_shape_topology":
            return True
        case _:
            assert_never(mode)


def _patch_bvh_dimension(patch_bvh: TriangleBVH | SegmentBVH, /) -> int:
    match patch_bvh:
        case SegmentBVH():
            return 2
        case TriangleBVH():
            return 3
        case _:
            assert_never(patch_bvh)


def _validate_real_1d_array(
    value: ArrayLike,
    name: str,
    expected_size: int | None = None,
    /,
) -> np.ndarray:
    arr = real_number_array(value, name)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 1D real array.")
    if expected_size is not None and arr.shape[0] != expected_size:
        raise ValueError(f"{name} must have length {expected_size}; got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_unit_interval_array(
    value: ArrayLike,
    name: str,
    expected_size: int,
    /,
) -> np.ndarray:
    arr = _validate_real_1d_array(value, name, expected_size)
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must lie in [0, 1].")
    return arr


def _validate_reference_coordinates(
    coordinates: ArrayLike,
    expected_count: int,
    /,
) -> np.ndarray:
    coords = real_number_array(coordinates, "reference_coordinates")
    if coords.ndim != 2 or coords.shape[0] != expected_count or coords.shape[1] < 1:
        raise ValueError(
            f"reference_coordinates must have shape ({expected_count}, d) with d >= 1."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("reference_coordinates must contain only finite values.")
    return coords


def _validate_constraint_map(
    constraint_map: ConstraintMap,
    sample_count: int,
    /,
) -> None:
    full_struct = constraint_map.full_space.structure()
    reduced_struct = constraint_map.reduced_space.structure()
    if (
        not isinstance(full_struct, jax.ShapeDtypeStruct)
        or full_struct.shape != (sample_count,)
        or not jnp.issubdtype(full_struct.dtype, jnp.floating)
    ):
        raise ValueError(
            f"constraint_map.full_space must be a real 1D floating space of size {sample_count}."
        )
    if (
        not isinstance(reduced_struct, jax.ShapeDtypeStruct)
        or reduced_struct.ndim != 1
        or reduced_struct.shape[0] < 1
        or not jnp.issubdtype(reduced_struct.dtype, jnp.floating)
    ):
        raise ValueError(
            "constraint_map.reduced_space must be a non-empty real 1D floating space."
        )


def _validate_single_leaf_bounds(bounds: Bounds, name: str, /) -> None:
    lower_leaves = jax.tree.leaves(bounds.lower)
    upper_leaves = jax.tree.leaves(bounds.upper)
    if len(lower_leaves) != 1 or len(upper_leaves) != 1:
        raise ValueError(
            f"{name} must specify scalar or single-array lower and upper bounds."
        )


def _validate_real_numeric_1d(
    value: ArrayLike,
    name: str,
    expected_size: int,
    target_dtype: jnp.dtype,
    /,
) -> Array:
    raw = jnp.asarray(value)
    if (
        jnp.issubdtype(raw.dtype, jnp.bool_)
        or jnp.issubdtype(raw.dtype, jnp.complexfloating)
        or not (
            jnp.issubdtype(raw.dtype, jnp.floating)
            or jnp.issubdtype(raw.dtype, jnp.integer)
        )
    ):
        raise TypeError(f"{name} must have a real numeric dtype.")
    if raw.shape != (expected_size,):
        raise ValueError(f"{name} must have shape ({expected_size},); got {raw.shape}.")
    return raw.astype(target_dtype)


def _validate_load_cases(load_cases: Sequence[LoadCase], /) -> tuple[LoadCase, ...]:
    cases = tuple(load_cases)
    if not cases or any(not isinstance(case, LoadCase) for case in cases):
        raise ValueError("load_cases must contain at least one LoadCase.")
    case_ids = tuple(case.case_id for case in cases)
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Load-case identifiers must be unique.")
    return cases


def _validate_reference_geometry(
    reference_coordinates: ArrayLike,
    reference_sdf: ArrayLike | None,
    bc_patch_blend: ImplicitBoundaryPatchBlend | None,
    sample_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray | None]:
    coords_host = _validate_reference_coordinates(reference_coordinates, sample_count)
    ref_sdf_host = (
        None
        if reference_sdf is None
        else _validate_real_1d_array(reference_sdf, "reference_sdf", sample_count)
    )
    if bc_patch_blend is not None:
        if ref_sdf_host is None:
            raise ValueError("reference_sdf is required when bc_patch_blend is provided.")
        patch_dim = _patch_bvh_dimension(bc_patch_blend.patch_bvh)
        if coords_host.shape[1] != patch_dim:
            raise ValueError(
                f"reference_coordinates trailing dimension {coords_host.shape[1]} "
                f"must match bc_patch_blend dimension {patch_dim}."
            )
    return coords_host, ref_sdf_host


def _design_problem_id(
    *,
    identifier: str,
    mode: ImplicitDesignMode,
    volume_fraction: float,
    density_filter: AbstractPreparedDensityFilter,
    material_interpolation: MaterialInterpolation,
    aggregation: Aggregation,
    cases: tuple[LoadCase, ...],
    coords_host: np.ndarray,
    ref_sdf_host: np.ndarray | None,
    bc_patch_blend: ImplicitBoundaryPatchBlend | None,
    constraint_map: ConstraintMap | None,
    nucleation: HiddenPhiNucleationPolicy,
    trust_policy: SurfaceDistanceTrustPolicy | None,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "implicit-shape-topology-design",
            "identity": identifier,
            "mode": mode,
            "volume_fraction": volume_fraction,
            "filter": density_filter.plan.filter_id,
            "material_interpolation": material_interpolation.interpolation_id,
            "aggregation": (aggregation.kind, aggregation.parameter),
            "load_cases": [(case.case_id, case.weight) for case in cases],
            "reference_coordinates": array_tree_fingerprint(coords_host),
            "reference_sdf": (
                None if ref_sdf_host is None else array_tree_fingerprint(ref_sdf_host)
            ),
            "bc_patch_blend": (
                None if bc_patch_blend is None else bc_patch_blend.blend_id
            ),
            "constraint_map": (
                None if constraint_map is None else constraint_map.constraint_id
            ),
            "nucleation_policy": nucleation.policy_id,
            "trust_policy": (None if trust_policy is None else trust_policy.policy_id),
        }
    )


def _unpack_design_pair(design_pair: object, /) -> tuple[Array, Array]:
    if not isinstance(design_pair, tuple) or len(design_pair) != 2:
        raise TypeError(
            "Implicit shape-topology design must be a (master_sdf, phi_interior) pair."
        )
    return jnp.asarray(design_pair[0]), jnp.asarray(design_pair[1])


@final
class HiddenPhiNucleationPolicy(StrictModule, NonTrainableState):
    """Static numerical policy for diffuse SDF coupling and interior void nucleation."""

    heaviside_bandwidth: float = eqx.field(static=True)
    void_floor: float = eqx.field(static=True)
    nucleation_threshold: float = eqx.field(static=True)
    allow_interior_nucleation: bool = eqx.field(static=True)
    reinitialize_interval: int = eqx.field(static=True)
    subresolution_rollback: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        heaviside_bandwidth: float = 0.05,
        void_floor: float = 1.0e-6,
        nucleation_threshold: float = 0.5,
        allow_interior_nucleation: bool = True,
        reinitialize_interval: int = 5,
        subresolution_rollback: bool = True,
    ) -> None:
        bandwidth = finite_real_scalar(heaviside_bandwidth, "heaviside_bandwidth")
        if bandwidth <= 0.0:
            raise ValueError("heaviside_bandwidth must be strictly positive.")
        floor = finite_real_scalar(void_floor, "void_floor")
        if not 0.0 < floor < 0.5:
            raise ValueError("void_floor must lie strictly in (0, 0.5).")
        threshold = finite_real_scalar(nucleation_threshold, "nucleation_threshold")
        if not floor < threshold <= 0.5:
            raise ValueError(
                "nucleation_threshold must satisfy void_floor < nucleation_threshold <= 0.5."
            )
        if not isinstance(allow_interior_nucleation, bool):
            raise TypeError("allow_interior_nucleation must be a bool.")
        interval = positive_integer(reinitialize_interval, "reinitialize_interval")
        if not isinstance(subresolution_rollback, bool):
            raise TypeError("subresolution_rollback must be a bool.")

        self.heaviside_bandwidth = bandwidth
        self.void_floor = floor
        self.nucleation_threshold = threshold
        self.allow_interior_nucleation = allow_interior_nucleation
        self.reinitialize_interval = interval
        self.subresolution_rollback = subresolution_rollback
        self.policy_id = canonical_fingerprint(
            {
                "kind": "hidden-phi-nucleation-policy",
                "heaviside_bandwidth": bandwidth,
                "void_floor": floor,
                "nucleation_threshold": threshold,
                "allow_interior_nucleation": allow_interior_nucleation,
                "reinitialize_interval": interval,
                "subresolution_rollback": subresolution_rollback,
            }
        )


@final
class ImplicitDesignStepEvidence(StrictModule):
    """Per-iteration diagnostics, trust/resolution gate outcomes, and nucleation trace."""

    step: Array
    objective: Array
    volume_ratio: Array
    state_accepted: Array
    adjoint_accepted: Array
    reinitialized: Array
    rollback_applied: Array
    trust_accepted: Array
    resolution_accepted: Array
    void_nucleated_fraction: Array

    def __init__(
        self,
        *,
        step: ArrayLike,
        objective: ArrayLike,
        volume_ratio: ArrayLike,
        state_accepted: ArrayLike,
        adjoint_accepted: ArrayLike,
        reinitialized: ArrayLike,
        rollback_applied: ArrayLike,
        trust_accepted: ArrayLike,
        resolution_accepted: ArrayLike,
        void_nucleated_fraction: ArrayLike,
    ) -> None:
        step_arr = jnp.asarray(step, dtype=jnp.int32)
        obj_arr = jnp.asarray(objective, dtype=jnp.float64)
        vol_arr = jnp.asarray(volume_ratio, dtype=jnp.float64)
        state_ok = jnp.asarray(state_accepted, dtype=jnp.bool_)
        adj_ok = jnp.asarray(adjoint_accepted, dtype=jnp.bool_)
        reinit_arr = jnp.asarray(reinitialized, dtype=jnp.bool_)
        rollback_arr = jnp.asarray(rollback_applied, dtype=jnp.bool_)
        trust_ok = jnp.asarray(trust_accepted, dtype=jnp.bool_)
        res_ok = jnp.asarray(resolution_accepted, dtype=jnp.bool_)
        nuc_arr = jnp.asarray(void_nucleated_fraction, dtype=jnp.float64)
        for name, value in (
            ("step", step_arr),
            ("objective", obj_arr),
            ("volume_ratio", vol_arr),
            ("state_accepted", state_ok),
            ("adjoint_accepted", adj_ok),
            ("reinitialized", reinit_arr),
            ("rollback_applied", rollback_arr),
            ("trust_accepted", trust_ok),
            ("resolution_accepted", res_ok),
            ("void_nucleated_fraction", nuc_arr),
        ):
            if value.ndim != 0:
                raise ValueError(f"{name} must be a scalar array.")
        self.step = step_arr
        self.objective = obj_arr
        self.volume_ratio = vol_arr
        self.state_accepted = state_ok
        self.adjoint_accepted = adj_ok
        self.reinitialized = reinit_arr
        self.rollback_applied = rollback_arr
        self.trust_accepted = trust_ok
        self.resolution_accepted = res_ok
        self.void_nucleated_fraction = nuc_arr


@final
class ImplicitSplitSensitivities(StrictModule):
    """Single-adjoint split sensitivities for boundary SDF and hidden interior phi."""

    objective: Array
    volume_ratio: Array
    sdf_gradient: Array
    full_sdf_gradient: Array
    phi_gradient: Array
    volume_sdf_gradient: Array
    volume_phi_gradient: Array
    state: PyTree[Array]
    adjoint: PyTree[Array]
    state_acceptance: StateAcceptanceEvidence
    adjoint_acceptance: AdjointAcceptanceEvidence
    state_status: Array
    adjoint_status: Array
    adjoint_solves: Array
    accepted: Array


@final
class ImplicitShapeTopologyResult(StrictModule):
    """Certified final implicit shape/topology design with step-level audit evidence."""

    final_sdf: Array
    final_full_sdf: Array
    final_phi_interior: Array
    physical_density: Array
    state: PyTree[Array]
    objective: Array
    volume_ratio: Array
    state_acceptance: StateAcceptanceEvidence
    adjoint_evidence: StateAdjointEvidence
    step_history: tuple[ImplicitDesignStepEvidence, ...]
    accepted: Array
    mode: ImplicitDesignMode = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)


@final
class _ImplicitStateResidual(StrictModule, NonTrainableState):
    """Dynamic callable PyTree evaluating mechanics residuals over load cases."""

    design: ImplicitShapeTopologyDesign
    full_space: bool = eqx.field(static=True)

    def __call__(
        self,
        states: PyTree[Any],
        design_pair: tuple[Array, Array],
        dynamic_args: Any,
    ) -> tuple[PyTree[Array], ...]:
        if not isinstance(states, tuple) or len(states) != len(self.design.load_cases):
            raise ValueError("states must contain one tuple entry per load case.")
        sdf, phi = _unpack_design_pair(design_pair)
        density = (
            self.design._effective_density_from_full(sdf, phi)
            if self.full_space
            else self.design.effective_density(sdf, phi)
        )
        material = self.design.material_interpolation(density)
        return tuple(
            self.design.state_residual(state, material, case, dynamic_args)
            for state, case in zip(states, self.design.load_cases, strict=True)
        )


@final
class _ImplicitObjective(StrictModule, NonTrainableState):
    """Dynamic callable PyTree evaluating aggregated multi-load response."""

    design: ImplicitShapeTopologyDesign
    full_space: bool = eqx.field(static=True)

    def __call__(
        self,
        states: PyTree[Any],
        design_pair: tuple[Array, Array],
        dynamic_args: Any,
    ) -> tuple[Array, Array]:
        if not isinstance(states, tuple) or len(states) != len(self.design.load_cases):
            raise ValueError("states must contain one tuple entry per load case.")
        sdf, phi = _unpack_design_pair(design_pair)
        density = (
            self.design._effective_density_from_full(sdf, phi)
            if self.full_space
            else self.design.effective_density(sdf, phi)
        )
        material = self.design.material_interpolation(density)
        values = jnp.stack(
            tuple(
                case.value(state, material, dynamic_args)
                for state, case in zip(states, self.design.load_cases, strict=True)
            )
        )
        weights = jnp.asarray(
            tuple(case.weight for case in self.design.load_cases),
            dtype=values.dtype,
        )
        return self.design.aggregation(values, weights), values


@final
class _ImplicitVolumeConstraint(StrictModule, NonTrainableState):
    """Dynamic callable PyTree evaluating design-only physical volume ratio."""

    design: ImplicitShapeTopologyDesign
    full_space: bool = eqx.field(static=True)

    def __call__(
        self,
        states: PyTree[Any],
        design_pair: tuple[Array, Array],
        dynamic_args: Any,
    ) -> Array:
        del states, dynamic_args
        sdf, phi = _unpack_design_pair(design_pair)
        density = (
            self.design._effective_density_from_full(sdf, phi)
            if self.full_space
            else self.design.effective_density(sdf, phi)
        )
        measures = self.design.density_filter.plan.measures.astype(density.dtype)
        return jnp.sum(density * measures) / jnp.sum(measures)


@final
class ImplicitShapeTopologyDesign(StrictModule, NonTrainableState):
    """Dual-field implicit SDF shape and hidden-phi void-nucleating mechanics design."""

    state_residual: Callable[..., Any]
    load_cases: tuple[LoadCase, ...]
    density_filter: AbstractPreparedDensityFilter
    material_interpolation: MaterialInterpolation
    aggregation: Aggregation
    volume_fraction: float = eqx.field(static=True)
    state_solver: AbstractStateSolver
    acceptance_policy: StateAcceptancePolicy
    reference_coordinates: Array
    reference_sdf: Array | None
    bc_patch_blend: ImplicitBoundaryPatchBlend | None
    constraint_map: ConstraintMap | None
    nucleation_policy: HiddenPhiNucleationPolicy
    trust_policy: SurfaceDistanceTrustPolicy | None
    mode: ImplicitDesignMode = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        state_residual: Callable[..., Any],
        load_cases: Sequence[LoadCase],
        density_filter: AbstractPreparedDensityFilter,
        material_interpolation: MaterialInterpolation,
        volume_fraction: float,
        state_solver: AbstractStateSolver,
        reference_coordinates: ArrayLike,
        *,
        aggregation: Aggregation | None = None,
        acceptance_policy: StateAcceptancePolicy | None = None,
        reference_sdf: ArrayLike | None = None,
        bc_patch_blend: ImplicitBoundaryPatchBlend | None = None,
        constraint_map: ConstraintMap | None = None,
        nucleation_policy: HiddenPhiNucleationPolicy | None = None,
        trust_policy: SurfaceDistanceTrustPolicy | None = None,
        mode: ImplicitDesignMode = "coupled_shape_topology",
        problem_id: str = "implicit-shape-topology",
    ) -> None:
        cases = _validate_load_cases(load_cases)
        fraction = finite_real_scalar(volume_fraction, "volume_fraction")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("volume_fraction must lie in (0, 1].")

        sample_count = density_filter.plan.measures.shape[0]
        coords_host, ref_sdf_host = _validate_reference_geometry(
            reference_coordinates, reference_sdf, bc_patch_blend, sample_count
        )
        if constraint_map is not None:
            _validate_constraint_map(constraint_map, sample_count)

        mode_ = parse(mode, ImplicitDesignMode, "mode")
        identifier = canonical_identifier(problem_id, "problem_id")
        aggregation_ = Aggregation() if aggregation is None else aggregation
        acceptance_ = (
            StateAcceptancePolicy() if acceptance_policy is None else acceptance_policy
        )
        nucleation_ = (
            HiddenPhiNucleationPolicy()
            if nucleation_policy is None
            else nucleation_policy
        )

        self.state_residual = state_residual
        self.load_cases = cases
        self.density_filter = density_filter
        self.material_interpolation = material_interpolation
        self.aggregation = aggregation_
        self.volume_fraction = fraction
        self.state_solver = state_solver
        self.acceptance_policy = acceptance_
        self.reference_coordinates = jnp.asarray(coords_host, dtype=jnp.float64)
        self.reference_sdf = (
            None if ref_sdf_host is None else jnp.asarray(ref_sdf_host, dtype=jnp.float64)
        )
        self.bc_patch_blend = bc_patch_blend
        self.constraint_map = constraint_map
        self.nucleation_policy = nucleation_
        self.trust_policy = trust_policy
        self.mode = mode_
        self.problem_id = _design_problem_id(
            identifier=identifier,
            mode=mode_,
            volume_fraction=fraction,
            density_filter=density_filter,
            material_interpolation=material_interpolation,
            aggregation=aggregation_,
            cases=cases,
            coords_host=coords_host,
            ref_sdf_host=ref_sdf_host,
            bc_patch_blend=bc_patch_blend,
            constraint_map=constraint_map,
            nucleation=nucleation_,
            trust_policy=trust_policy,
        )

    @property
    def sample_count(self) -> int:
        return self.reference_coordinates.shape[0]

    @property
    def master_count(self) -> int:
        if self.constraint_map is None:
            return self.sample_count
        return self.constraint_map.reduced_space.size

    def expand_sdf(self, master_sdf: ArrayLike, /) -> Array:
        """Expand master-space SDF through ``constraint_map`` to full mesh space."""
        sdf = jnp.asarray(master_sdf)
        if not jnp.issubdtype(sdf.dtype, jnp.floating):
            raise TypeError("master_sdf must be real-valued and floating.")
        if self.constraint_map is None:
            if sdf.shape != (self.sample_count,):
                raise ValueError(
                    f"master_sdf must have shape ({self.sample_count},); got {sdf.shape}."
                )
            return sdf
        reduced_struct = self.constraint_map.reduced_space.structure()
        if not isinstance(reduced_struct, jax.ShapeDtypeStruct):
            raise TypeError("constraint_map.reduced_space must be an ArraySpace.")
        expanded = self.constraint_map.homogeneous_correction(
            sdf.astype(reduced_struct.dtype)
        )
        if not eqx.is_array(expanded):
            raise TypeError("constraint_map.homogeneous_correction must return an Array.")
        return expanded.astype(sdf.dtype)

    def _blend_full_sdf(self, full_sdf: Array, /) -> Array:
        if self.bc_patch_blend is None:
            return full_sdf
        if self.reference_sdf is None:
            raise RuntimeError(
                "Internal invariant failed: bc_patch_blend active without reference_sdf."
            )
        return self.bc_patch_blend.blend(
            self.reference_coordinates,
            self.reference_sdf,
            full_sdf,
        )

    def realize_full_sdf(self, master_sdf: ArrayLike, /) -> Array:
        """Return the expanded and BC-patch-blended physical full-space SDF."""
        return self._blend_full_sdf(self.expand_sdf(master_sdf))

    def _sdf_indicator_from_full(self, full_sdf: Array, /) -> Array:
        if full_sdf.shape != (self.sample_count,):
            raise ValueError(
                f"full_sdf must have shape ({self.sample_count},); got {full_sdf.shape}."
            )
        blended = self._blend_full_sdf(full_sdf)
        dtype = blended.dtype
        eps = jnp.asarray(self.nucleation_policy.heaviside_bandwidth, dtype=dtype)
        floor = jnp.asarray(self.nucleation_policy.void_floor, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        raw = half * (one - jnp.tanh(blended / eps))
        return jnp.clip(raw, floor, one)

    def sdf_indicator(self, master_sdf: ArrayLike, /) -> Array:
        """Evaluate the smooth negative-inside SDF indicator clamped above ``void_floor``."""
        return self._sdf_indicator_from_full(self.expand_sdf(master_sdf))

    def _effective_density_from_full(
        self,
        full_sdf: Array,
        phi_interior: Array,
        /,
    ) -> Array:
        h_sdf = self._sdf_indicator_from_full(full_sdf)
        phi = _validate_real_numeric_1d(
            phi_interior, "phi_interior", self.sample_count, h_sdf.dtype
        )
        match self.mode:
            case "boundary_shape":
                return h_sdf
            case "hidden_phi_topology":
                phi_filtered = self.density_filter.apply(phi).astype(h_sdf.dtype)
                return jax.lax.stop_gradient(h_sdf) + (
                    phi_filtered - jax.lax.stop_gradient(phi_filtered)
                )
            case "coupled_shape_topology":
                phi_filtered = self.density_filter.apply(phi).astype(h_sdf.dtype)
                return h_sdf + (phi_filtered - jax.lax.stop_gradient(phi_filtered))
            case _:
                assert_never(self.mode)

    def effective_density(
        self,
        master_sdf: ArrayLike,
        phi_interior: ArrayLike,
        /,
    ) -> Array:
        """Evaluate forward SDF density with mode-specific straight-through hidden-phi coupling."""
        full_sdf = self.expand_sdf(master_sdf)
        return self._effective_density_from_full(full_sdf, jnp.asarray(phi_interior))

    def material_parameters(
        self,
        master_sdf: ArrayLike,
        phi_interior: ArrayLike,
        /,
    ) -> Array:
        """Evaluate SIMP material parameters at the realized physical density."""
        return self.material_interpolation(
            self.effective_density(master_sdf, phi_interior)
        )

    def volume_ratio(
        self,
        master_sdf: ArrayLike,
        phi_interior: ArrayLike,
        /,
    ) -> Array:
        """Evaluate measure-weighted physical volume fraction."""
        density = self.effective_density(master_sdf, phi_interior)
        measures = self.density_filter.plan.measures.astype(density.dtype)
        return jnp.sum(density * measures) / jnp.sum(measures)

    def load_values(
        self,
        states: PyTree[Any],
        master_sdf: ArrayLike,
        phi_interior: ArrayLike,
        /,
        *,
        args: Any = None,
    ) -> Array:
        """Evaluate every load-case response functional at ``(states, master_sdf, phi_interior)``."""
        if not isinstance(states, tuple) or len(states) != len(self.load_cases):
            raise ValueError("states must contain one tuple entry per load case.")
        material = self.material_parameters(master_sdf, phi_interior)
        return jnp.stack(
            tuple(
                case.value(state, material, args)
                for state, case in zip(states, self.load_cases, strict=True)
            )
        )

    def _build_state_design_problem(
        self,
        *,
        full_space: bool,
        sdf_bounds: Bounds | None,
        phi_bounds: Bounds | None,
    ) -> StateDesignProblem:
        sdf_b = Bounds(-1.0, 1.0) if sdf_bounds is None else sdf_bounds
        phi_b = Bounds(0.0, 1.0) if phi_bounds is None else phi_bounds
        _validate_single_leaf_bounds(sdf_b, "sdf_bounds")
        _validate_single_leaf_bounds(phi_b, "phi_bounds")
        combined_bounds = Bounds(
            (sdf_b.lower, phi_b.lower),
            (sdf_b.upper, phi_b.upper),
        )
        volume_constraint = StateDesignConstraint(
            _ImplicitVolumeConstraint(self, full_space=full_space),
            upper=self.volume_fraction,
            constraint_id=f"{self.problem_id}/volume",
            depends_on_state=False,
        )
        return StateDesignProblem(
            _ImplicitStateResidual(self, full_space=full_space),
            _ImplicitObjective(self, full_space=full_space),
            state_solver=self.state_solver,
            acceptance_policy=self.acceptance_policy,
            design_bounds=combined_bounds,
            constraints=(volume_constraint,),
            has_aux=True,
            problem_id=self.problem_id,
        )

    @checked
    def as_state_design_problem(
        self,
        /,
        *,
        sdf_bounds: Bounds | None = None,
        phi_bounds: Bounds | None = None,
    ) -> StateDesignProblem:
        """Lower to Phydrax's canonical ``StateDesignProblem`` over ``(master_sdf, phi_interior)``.

        Restricted to ``mode="boundary_shape"`` where primal values and reverse-mode
        sensitivities are mutually consistent for external reduced-space solvers.
        Straight-through hidden-phi modes use :meth:`split_sensitivities` or
        :func:`solve_implicit_shape_topology`.
        """
        match self.mode:
            case "boundary_shape":
                return self._build_state_design_problem(
                    full_space=False,
                    sdf_bounds=sdf_bounds,
                    phi_bounds=phi_bounds,
                )
            case "hidden_phi_topology" | "coupled_shape_topology":
                raise ValueError(
                    f"as_state_design_problem() requires mode='boundary_shape'; "
                    f"straight-through mode {self.mode!r} must use "
                    "split_sensitivities() or solve_implicit_shape_topology()."
                )
            case _:
                assert_never(self.mode)

    @checked
    def split_sensitivities(
        self,
        master_sdf: ArrayLike,
        phi_interior: ArrayLike,
        initial_state: PyTree[Any],
        /,
        *,
        args: Any = None,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> ImplicitSplitSensitivities:
        """Compute objective and volume split sensitivities with a single adjoint solve."""
        sdf_arr = jnp.asarray(master_sdf)
        if not jnp.issubdtype(sdf_arr.dtype, jnp.floating):
            raise TypeError("master_sdf must be real-valued and floating.")
        phi_arr = _validate_real_numeric_1d(
            phi_interior, "phi_interior", self.sample_count, sdf_arr.dtype
        )

        full_sdf = self.expand_sdf(sdf_arr)
        full_problem = self._build_state_design_problem(
            full_space=True,
            sdf_bounds=None,
            phi_bounds=None,
        )
        linearization = prepare_state_design_linearization(
            full_problem,
            (full_sdf, phi_arr),
            initial_state,
            args=args,
            linear_policy=linear_policy,
        )
        obj_vjp = state_design_response_vjp(linearization)
        if obj_vjp.adjoint_acceptance is None:
            raise RuntimeError(
                "Objective response omitted its required adjoint evidence."
            )
        vol_fn = full_problem.constraints[0].function
        vol_vjp = state_design_response_vjp(
            linearization,
            vol_fn,
            depends_on_state=False,
        )

        g_full_sdf, g_phi = _unpack_design_pair(obj_vjp.design_cotangent)
        gv_full_sdf, gv_phi = _unpack_design_pair(vol_vjp.design_cotangent)
        if self.constraint_map is not None:
            full_struct = self.constraint_map.full_space.structure()
            if not isinstance(full_struct, jax.ShapeDtypeStruct):
                raise TypeError("constraint_map.full_space must be an ArraySpace.")
            pulled_obj = self.constraint_map.pullback_dual(
                g_full_sdf.astype(full_struct.dtype)
            )
            pulled_vol = self.constraint_map.pullback_dual(
                gv_full_sdf.astype(full_struct.dtype)
            )
            if not eqx.is_array(pulled_obj) or not eqx.is_array(pulled_vol):
                raise TypeError("constraint_map.pullback_dual must return an Array.")
            g_master_sdf = pulled_obj.astype(sdf_arr.dtype)
            gv_master_sdf = pulled_vol.astype(sdf_arr.dtype)
        else:
            g_master_sdf = g_full_sdf
            gv_master_sdf = gv_full_sdf

        state_status = (
            jnp.asarray(OptimizationStatus.SUCCESS.value, dtype=jnp.int32)
            if linearization.state_result is None
            else linearization.state_result.status
        )
        adjoint_status = (
            jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
            if obj_vjp.linear_result is None
            else obj_vjp.linear_result.status
        )
        accepted = (
            obj_vjp.accepted
            & vol_vjp.accepted
            & jnp.all(jnp.isfinite(g_master_sdf))
            & jnp.all(jnp.isfinite(gv_master_sdf))
        )
        return ImplicitSplitSensitivities(
            objective=jnp.asarray(obj_vjp.values, dtype=jnp.float64),
            volume_ratio=jnp.asarray(vol_vjp.values, dtype=jnp.float64),
            sdf_gradient=g_master_sdf,
            full_sdf_gradient=g_full_sdf,
            phi_gradient=g_phi,
            volume_sdf_gradient=gv_master_sdf,
            volume_phi_gradient=gv_phi,
            state=linearization.state,
            adjoint=obj_vjp.adjoint,
            state_acceptance=obj_vjp.state_acceptance,
            adjoint_acceptance=obj_vjp.adjoint_acceptance,
            state_status=state_status,
            adjoint_status=adjoint_status,
            adjoint_solves=jnp.asarray(1, dtype=jnp.int32),
            accepted=accepted,
        )


def _bc_freeze_weights(
    design: ImplicitShapeTopologyDesign,
    dtype: jnp.dtype,
    /,
) -> Array:
    if design.bc_patch_blend is None:
        return jnp.ones((design.sample_count,), dtype=dtype)
    return design.bc_patch_blend.weights(design.reference_coordinates).astype(dtype)


def _project_full_delta_to_master(
    design: ImplicitShapeTopologyDesign,
    full_delta: Array,
    /,
) -> Array:
    if design.constraint_map is None:
        return full_delta
    full_struct = design.constraint_map.full_space.structure()
    if not isinstance(full_struct, jax.ShapeDtypeStruct):
        raise TypeError("constraint_map.full_space must be an ArraySpace.")
    delta_cast = full_delta.astype(full_struct.dtype)
    ones = jnp.ones((design.sample_count,), dtype=full_struct.dtype)
    numerator = design.constraint_map.pullback_dual(delta_cast)
    denominator = design.constraint_map.pullback_dual(ones)
    if not eqx.is_array(numerator) or not eqx.is_array(denominator):
        raise TypeError("constraint_map.pullback_dual must return an Array.")
    tiny = jnp.asarray(1.0e-12, dtype=full_struct.dtype)
    projected = jnp.where(
        jnp.abs(denominator) > tiny,
        numerator
        / jnp.where(jnp.abs(denominator) > tiny, denominator, jnp.ones_like(denominator)),
        jnp.zeros_like(numerator),
    )
    return projected.astype(full_delta.dtype)


def _master_design_mask(design: ImplicitShapeTopologyDesign, /) -> Array:
    """Return master-space boolean mask freezing any DOF coupled to ``~design_mask``."""
    design_mask = design.density_filter.plan.design_mask
    if design.constraint_map is None:
        return design_mask
    full_struct = design.constraint_map.full_space.structure()
    if not isinstance(full_struct, jax.ShapeDtypeStruct):
        raise TypeError("constraint_map.full_space must be an ArraySpace.")
    dtype = full_struct.dtype
    indices = jnp.arange(1, design.sample_count + 1, dtype=dtype)
    fixed_probe = jnp.where(
        design_mask,
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype)
        + indices / jnp.asarray(design.sample_count + 1, dtype=dtype),
    )
    touched = design.constraint_map.pullback_dual(fixed_probe)
    if not eqx.is_array(touched):
        raise TypeError("constraint_map.pullback_dual must return an Array.")
    return jnp.abs(touched) <= jnp.asarray(1.0e-12, dtype=dtype)


def _bisect_sdf_step(
    design: ImplicitShapeTopologyDesign,
    sdf: Array,
    sens: ImplicitSplitSensitivities,
    step_size: float,
    /,
) -> Array:
    dtype = sdf.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(1.0e-12, dtype=dtype)
    step = jnp.asarray(step_size, dtype=dtype)
    sdf_free_mask = _master_design_mask(design)
    g_s = jnp.where(sdf_free_mask, sens.sdf_gradient.astype(dtype), zero)
    gv_s = jnp.where(sdf_free_mask, sens.volume_sdf_gradient.astype(dtype), zero)
    g_norm = jnp.max(jnp.abs(g_s))
    gv_norm = jnp.max(jnp.abs(gv_s))
    has_signal = (g_norm > tiny) | (gv_norm > tiny)
    g_hat = jnp.where(g_norm > tiny, g_s / jnp.maximum(g_norm, tiny), jnp.zeros_like(g_s))
    gv_hat = jnp.where(
        gv_norm > tiny, gv_s / jnp.maximum(gv_norm, tiny), jnp.zeros_like(gv_s)
    )
    measures = design.density_filter.plan.measures.astype(dtype)
    total_measure = jnp.sum(measures)

    def candidate(mu: Array) -> Array:
        combined = jnp.where(sdf_free_mask, g_hat + mu * gv_hat, zero)
        scale = jnp.maximum(jnp.max(jnp.abs(combined)), one)
        return jnp.where(sdf_free_mask, sdf - step * (combined / scale), sdf)

    def volume_of(cand_sdf: Array) -> Array:
        return (
            jnp.sum(design.sdf_indicator(cand_sdf).astype(dtype) * measures)
            / total_measure
        )

    v_curr = volume_of(sdf)
    v_target = jnp.asarray(design.volume_fraction, dtype=dtype)
    cand_zero = candidate(zero)
    v_zero = volume_of(cand_zero)
    mu_hi = jnp.asarray(_MU_UPPER_BOUND, dtype=dtype)
    v_hi = volume_of(candidate(mu_hi))
    effective_target = jnp.where(
        v_hi <= v_target,
        v_target,
        v_hi + jnp.asarray(0.35, dtype=dtype) * jnp.maximum(v_curr - v_hi, zero),
    )

    def bisect_body(_: Array, bracket: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bracket
        mid = jnp.asarray(0.5, dtype=dtype) * (lo + hi)
        too_high = volume_of(candidate(mid)) > effective_target
        return (jnp.where(too_high, mid, lo), jnp.where(too_high, hi, mid))

    _, hi = jax.lax.fori_loop(0, _BISECTION_STEPS, bisect_body, (zero, mu_hi))
    selected = jnp.where(v_zero <= v_target, cand_zero, candidate(hi))
    return jnp.where(has_signal, selected, sdf)


def _bisect_phi_step(
    design: ImplicitShapeTopologyDesign,
    phi: Array,
    sens: ImplicitSplitSensitivities,
    phi_step_size: float,
    bc_weights: Array,
    /,
) -> Array:
    dtype = phi.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(1.0e-12, dtype=dtype)
    step = jnp.asarray(phi_step_size, dtype=dtype)

    design_mask = design.density_filter.plan.design_mask
    fixed_density = design.density_filter.plan.fixed_density.astype(dtype)
    free_mask = design_mask & (bc_weights > zero)
    measures = design.density_filter.plan.measures.astype(dtype)
    total_measure = jnp.sum(measures)

    g_free = jnp.where(free_mask, sens.phi_gradient.astype(dtype), zero)
    gv_free = jnp.where(free_mask, sens.volume_phi_gradient.astype(dtype), zero)
    g_norm = jnp.max(jnp.abs(g_free))
    gv_norm = jnp.max(jnp.abs(gv_free))
    has_signal = (g_norm > tiny) | (gv_norm > tiny)
    g_hat = jnp.where(
        g_norm > tiny, g_free / jnp.maximum(g_norm, tiny), jnp.zeros_like(g_free)
    )
    gv_hat = jnp.where(
        gv_norm > tiny, gv_free / jnp.maximum(gv_norm, tiny), jnp.zeros_like(gv_free)
    )

    def candidate(mu: Array) -> Array:
        combined = jnp.where(free_mask, g_hat + mu * gv_hat, zero)
        scale = jnp.maximum(jnp.max(jnp.abs(combined)), one)
        updated = jnp.clip(phi - step * (combined / scale), zero, one)
        return jnp.where(free_mask, updated, jnp.where(design_mask, phi, fixed_density))

    def volume_of(cand_phi: Array) -> Array:
        return jnp.sum(cand_phi * measures) / total_measure

    v_curr = volume_of(phi)
    v_target = jnp.asarray(design.volume_fraction, dtype=dtype)
    cand_zero = candidate(zero)
    v_zero = volume_of(cand_zero)
    mu_hi = jnp.asarray(_MU_UPPER_BOUND, dtype=dtype)
    v_hi = volume_of(candidate(mu_hi))

    excess = jnp.maximum(v_curr - v_target, zero)
    desired_drop = jnp.maximum(jnp.asarray(0.25, dtype=dtype), excess) * step
    desired_target = jnp.maximum(v_target, v_curr - desired_drop)
    min_step_target = v_hi + jnp.asarray(0.1, dtype=dtype) * jnp.maximum(
        v_curr - v_hi, zero
    )
    effective_target = jnp.where(
        v_hi <= v_target,
        desired_target,
        jnp.maximum(desired_target, min_step_target),
    )

    def bisect_body(_: Array, bracket: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bracket
        mid = jnp.asarray(0.5, dtype=dtype) * (lo + hi)
        too_high = volume_of(candidate(mid)) > effective_target
        return (jnp.where(too_high, mid, lo), jnp.where(too_high, hi, mid))

    _, hi = jax.lax.fori_loop(0, _BISECTION_STEPS, bisect_body, (zero, mu_hi))
    selected = jnp.where(v_zero <= v_target, cand_zero, candidate(hi))
    return jnp.where(has_signal, selected, phi)


def _nucleate_interior_voids(
    design: ImplicitShapeTopologyDesign,
    master_sdf: Array,
    phi_next: Array,
    bc_weights: Array,
    /,
) -> tuple[Array, Array]:
    dtype = master_sdf.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    eps = jnp.asarray(design.nucleation_policy.heaviside_bandwidth, dtype=dtype)
    floor = jnp.asarray(design.nucleation_policy.void_floor, dtype=dtype)
    threshold = jnp.asarray(design.nucleation_policy.nucleation_threshold, dtype=dtype)

    prev_full = design.realize_full_sdf(master_sdf).astype(dtype)
    design_mask = design.density_filter.plan.design_mask
    nucleate_mask = (phi_next < threshold) & design_mask & (bc_weights > zero)
    arg = jnp.clip(one - two * phi_next, zero, one - two * floor)
    target_void_sdf = eps * jnp.arctanh(arg)
    raw_delta = jnp.where(
        nucleate_mask,
        jnp.maximum(target_void_sdf - prev_full, zero),
        zero,
    )
    blended_delta = bc_weights * raw_delta
    master_mask = _master_design_mask(design)
    master_delta = jnp.where(
        master_mask, _project_full_delta_to_master(design, blended_delta), zero
    )
    updated_master = master_sdf + master_delta
    next_full = design.realize_full_sdf(updated_master).astype(dtype)

    measures = design.density_filter.plan.measures.astype(dtype)
    newly_nucleated = nucleate_mask & (prev_full <= zero) & (next_full > zero)
    nucleated_fraction = jnp.sum(jnp.where(newly_nucleated, measures, zero)) / jnp.sum(
        measures
    )
    return updated_master, nucleated_fraction


def _propose_design_update(
    design: ImplicitShapeTopologyDesign,
    current_sdf: Array,
    current_phi: Array,
    sens: ImplicitSplitSensitivities,
    step_size: float,
    /,
) -> tuple[Array, Array, Array]:
    dtype = current_sdf.dtype
    bc_weights = _bc_freeze_weights(design, dtype)
    cand_sdf = (
        _bisect_sdf_step(design, current_sdf, sens, step_size)
        if _uses_sdf_sensitivity(design.mode)
        else current_sdf
    )
    if (
        _uses_hidden_phi(design.mode)
        and design.nucleation_policy.allow_interior_nucleation
    ):
        phi_step = min(0.5, 4.0 * step_size)
        cand_phi = _bisect_phi_step(design, current_phi, sens, phi_step, bc_weights)
        cand_sdf, void_frac = _nucleate_interior_voids(
            design, cand_sdf, cand_phi, bc_weights
        )
    else:
        cand_phi = current_phi
        void_frac = jnp.asarray(0.0, dtype=dtype)
    return cand_sdf, cand_phi, void_frac


def _apply_reinitializer(
    design: ImplicitShapeTopologyDesign,
    reinitializer: Callable[..., Any],
    master_sdf: Array,
    /,
) -> tuple[Array, bool]:
    full_sdf = design.realize_full_sdf(master_sdf)
    raw_output = reinitializer(full_sdf, design.reference_coordinates)
    evidence: SDFReinitializationEvidence | None = None
    if isinstance(raw_output, tuple) and len(raw_output) == 2:
        reinit_field, second = raw_output
        if not isinstance(second, SDFReinitializationEvidence):
            raise TypeError(
                "reinitializer tuple output must be (Array, SDFReinitializationEvidence)."
            )
        evidence = second
    else:
        reinit_field = raw_output
    reinit_arr = jnp.asarray(reinit_field, dtype=master_sdf.dtype)
    if reinit_arr.shape != full_sdf.shape:
        raise ValueError(
            f"reinitializer must return shape {full_sdf.shape}; got {reinit_arr.shape}."
        )
    finite_ok = jax.device_get(jnp.all(jnp.isfinite(reinit_arr)))
    evidence_ok = True if evidence is None else jax.device_get(evidence.accepted)
    if not (finite_ok and evidence_ok):
        return master_sdf, False
    zero = jnp.asarray(0.0, dtype=master_sdf.dtype)
    design_mask = design.density_filter.plan.design_mask
    bc_weights = _bc_freeze_weights(design, master_sdf.dtype)
    full_delta = jnp.where(design_mask, bc_weights * (reinit_arr - full_sdf), zero)
    master_mask = _master_design_mask(design)
    master_delta = jnp.where(
        master_mask, _project_full_delta_to_master(design, full_delta), zero
    )
    return master_sdf + master_delta, True


def _extract_surface(
    surface_extractor: Callable[..., TriangleMesh],
    full_sdf: Array,
    coordinates: Array,
    /,
) -> TriangleMesh:
    mesh = surface_extractor(full_sdf, coordinates)
    if not isinstance(mesh, TriangleMesh):
        raise TypeError("surface_extractor must return a TriangleMesh.")
    return mesh


def _evaluate_resolution_audit(
    resolution_auditor: Callable[..., Any],
    full_sdf: Array,
    coordinates: Array,
    surface_mesh: TriangleMesh | None,
    /,
) -> bool:
    outcome = resolution_auditor(full_sdf, coordinates, surface_mesh)
    if isinstance(outcome, UnfittedResolutionEvidence):
        return outcome.accepted
    if isinstance(outcome, SupportRigidModeEvidence):
        return True if jax.device_get(outcome.constrained) else False
    if isinstance(outcome, bool):
        return outcome
    raise TypeError(
        "resolution_auditor must return UnfittedResolutionEvidence, "
        "SupportRigidModeEvidence, or bool."
    )


def _validate_forest_transition_state(
    transition: ForestFieldTransition,
    state: PyTree[Any],
    /,
) -> None:
    expected = transition.routes.relation.source_size
    for leaf in jax.tree.leaves(state):
        arr = jnp.asarray(leaf)
        if arr.ndim == 0 or arr.shape[0] != expected:
            raise ValueError(
                f"ForestFieldTransition source capacity ({expected}) does not "
                f"match state leaf shape {arr.shape}."
            )


def _warm_start_state(
    state_transition: ForestFieldTransition | Callable[..., Any] | None,
    current_state: PyTree[Array],
    prev_full_sdf: Array,
    cand_full_sdf: Array,
    /,
    *,
    transition_applied: bool = False,
) -> tuple[PyTree[Array], bool]:
    if state_transition is None:
        return current_state, transition_applied
    if isinstance(state_transition, ForestFieldTransition):
        if transition_applied:
            return current_state, True
        _validate_forest_transition_state(state_transition, current_state)
        leaves, treedef = jax.tree.flatten(current_state)
        transferred = tuple(state_transition.routes.apply(leaf) for leaf in leaves)
        successful = jax.tree.reduce(
            jnp.logical_and,
            tuple(result.successful for result in transferred),
            initializer=jnp.asarray(True),
        )
        if not bool(jax.device_get(successful)):
            raise ValueError(
                "ForestFieldTransition failed conservation or finiteness validation."
            )
        return jax.tree.unflatten(
            treedef, [result.values for result in transferred]
        ), True
    warm = state_transition(current_state, prev_full_sdf, cand_full_sdf)
    if jax.tree.structure(warm) != jax.tree.structure(current_state):
        raise ValueError(
            "state_transition must preserve the mechanics state PyTree structure."
        )
    return jax.tree.map(jnp.asarray, warm), transition_applied


def _reference_state_for_certification(
    initial_state: PyTree[Any],
    current_state: PyTree[Array],
    /,
) -> PyTree[Array]:
    init_leaves, init_def = jax.tree.flatten(initial_state)
    curr_leaves, curr_def = jax.tree.flatten(current_state)
    if init_def == curr_def and all(
        jnp.asarray(left).shape == right.shape
        for left, right in zip(init_leaves, curr_leaves, strict=True)
    ):
        return jax.tree.map(
            lambda left, right: jnp.asarray(left, dtype=right.dtype),
            initial_state,
            current_state,
        )
    return jax.tree.map(jnp.zeros_like, current_state)


def _certify_final_design(
    design: ImplicitShapeTopologyDesign,
    final_sdf: Array,
    final_phi: Array,
    sens: ImplicitSplitSensitivities,
    initial_state: PyTree[Any],
    args: Any,
    /,
) -> tuple[PyTree[Array], StateAcceptanceEvidence, StateAdjointEvidence]:
    state_problem = design._build_state_design_problem(
        full_space=False,
        sdf_bounds=None,
        phi_bounds=None,
    )
    ref_state = _reference_state_for_certification(initial_state, sens.state)
    design_pair = (final_sdf, final_phi)
    verified = state_problem.solve_state(design_pair, ref_state, args=args)
    adjoint_evidence = certify_state_adjoint(
        state_problem,
        verified.state,
        design_pair,
        sens.adjoint,
        reference_state=ref_state,
        state_status=verified.status,
        adjoint_status=sens.adjoint_status,
        args=args,
    )
    return verified.state, verified.acceptance, adjoint_evidence


def _rollback_step_evidence(
    step_index: int,
    current_sens: ImplicitSplitSensitivities,
    *,
    state_accepted: Array,
    adjoint_accepted: Array,
    trust_ok: bool,
    resolution_ok: bool,
) -> ImplicitDesignStepEvidence:
    return ImplicitDesignStepEvidence(
        step=step_index,
        objective=current_sens.objective,
        volume_ratio=current_sens.volume_ratio,
        state_accepted=state_accepted,
        adjoint_accepted=adjoint_accepted,
        reinitialized=False,
        rollback_applied=True,
        trust_accepted=trust_ok,
        resolution_accepted=resolution_ok,
        void_nucleated_fraction=0.0,
    )


@final
class _OuterLoopState(StrictModule):
    """Last certified outer-loop design, sensitivities, surface mesh, and step size."""

    sdf: Array
    full_sdf: Array
    phi: Array
    sens: ImplicitSplitSensitivities
    mesh: TriangleMesh | None
    step_size: float = eqx.field(static=True)
    transition_applied: bool = eqx.field(static=True)

    def with_halved_step(self) -> _OuterLoopState:
        return _OuterLoopState(
            sdf=self.sdf,
            full_sdf=self.full_sdf,
            phi=self.phi,
            sens=self.sens,
            mesh=self.mesh,
            step_size=0.5 * self.step_size,
            transition_applied=self.transition_applied,
        )


def _audit_candidate_geometry(
    design: ImplicitShapeTopologyDesign,
    cand_full_sdf: Array,
    current_mesh: TriangleMesh | None,
    surface_extractor: Callable[..., TriangleMesh] | None,
    resolution_auditor: Callable[..., Any] | None,
    /,
) -> tuple[TriangleMesh | None, bool, bool]:
    cand_mesh = (
        None
        if surface_extractor is None
        else _extract_surface(
            surface_extractor, cand_full_sdf, design.reference_coordinates
        )
    )
    trust_ok = True
    if (
        design.trust_policy is not None
        and cand_mesh is not None
        and current_mesh is not None
    ):
        trust_ok = audit_surface_distance_trust(
            cand_mesh, current_mesh, policy=design.trust_policy
        ).accepted
    resolution_ok = (
        True
        if resolution_auditor is None
        else _evaluate_resolution_audit(
            resolution_auditor,
            cand_full_sdf,
            design.reference_coordinates,
            cand_mesh,
        )
    )
    return cand_mesh, trust_ok, resolution_ok


def _execute_design_step(
    design: ImplicitShapeTopologyDesign,
    loop_state: _OuterLoopState,
    step_idx: int,
    *,
    reinitializer: Callable[..., Any] | None,
    surface_extractor: Callable[..., TriangleMesh] | None,
    resolution_auditor: Callable[..., Any] | None,
    state_transition: ForestFieldTransition | Callable[..., Any] | None,
    linear_policy: LinearSolvePolicy | None,
    args: Any,
) -> tuple[_OuterLoopState, ImplicitDesignStepEvidence]:
    cand_sdf, cand_phi, void_frac = _propose_design_update(
        design,
        loop_state.sdf,
        loop_state.phi,
        loop_state.sens,
        loop_state.step_size,
    )
    reinit_applied = False
    if (
        reinitializer is not None
        and (step_idx + 1) % design.nucleation_policy.reinitialize_interval == 0
    ):
        cand_sdf, reinit_applied = _apply_reinitializer(design, reinitializer, cand_sdf)
    cand_full_sdf = design.realize_full_sdf(cand_sdf)
    cand_mesh, trust_ok, resolution_ok = _audit_candidate_geometry(
        design,
        cand_full_sdf,
        loop_state.mesh,
        surface_extractor,
        resolution_auditor,
    )
    if (not trust_ok) or (
        not resolution_ok and design.nucleation_policy.subresolution_rollback
    ):
        return loop_state.with_halved_step(), _rollback_step_evidence(
            step_idx,
            loop_state.sens,
            state_accepted=loop_state.sens.state_acceptance.accepted,
            adjoint_accepted=loop_state.sens.adjoint_acceptance.accepted,
            trust_ok=trust_ok,
            resolution_ok=resolution_ok,
        )

    warm_state, next_transition_applied = _warm_start_state(
        state_transition,
        loop_state.sens.state,
        loop_state.full_sdf,
        cand_full_sdf,
        transition_applied=loop_state.transition_applied,
    )
    cand_sens = design.split_sensitivities(
        cand_sdf,
        cand_phi,
        warm_state,
        args=args,
        linear_policy=linear_policy,
    )
    if not jax.device_get(cand_sens.accepted):
        return loop_state.with_halved_step(), _rollback_step_evidence(
            step_idx,
            loop_state.sens,
            state_accepted=cand_sens.state_acceptance.accepted,
            adjoint_accepted=cand_sens.adjoint_acceptance.accepted,
            trust_ok=trust_ok,
            resolution_ok=resolution_ok,
        )

    next_state = _OuterLoopState(
        sdf=cand_sdf,
        full_sdf=cand_full_sdf,
        phi=cand_phi,
        sens=cand_sens,
        mesh=cand_mesh,
        step_size=loop_state.step_size,
        transition_applied=next_transition_applied,
    )
    evidence = ImplicitDesignStepEvidence(
        step=step_idx,
        objective=cand_sens.objective,
        volume_ratio=cand_sens.volume_ratio,
        state_accepted=cand_sens.state_acceptance.accepted,
        adjoint_accepted=cand_sens.adjoint_acceptance.accepted,
        reinitialized=reinit_applied,
        rollback_applied=False,
        trust_accepted=trust_ok,
        resolution_accepted=resolution_ok,
        void_nucleated_fraction=void_frac,
    )
    return next_state, evidence


@checked
def solve_implicit_shape_topology(
    design: ImplicitShapeTopologyDesign,
    initial_sdf: ArrayLike,
    initial_state: PyTree[Any],
    /,
    *,
    initial_phi_interior: ArrayLike | None = None,
    steps: int = 10,
    step_size: float = 0.05,
    reinitializer: Callable[..., Any] | None = None,
    surface_extractor: Callable[..., TriangleMesh] | None = None,
    resolution_auditor: Callable[..., Any] | None = None,
    state_transition: ForestFieldTransition | Callable[..., Any] | None = None,
    linear_policy: LinearSolvePolicy | None = None,
    args: Any = None,
) -> ImplicitShapeTopologyResult:
    """Run dual-field implicit shape and hidden-phi void-nucleating optimization."""
    step_count = nonnegative_integer(steps, "steps")
    current_step_size = positive_finite_float(step_size, "step_size")
    if design.trust_policy is not None and surface_extractor is None:
        raise ValueError(
            "surface_extractor is required when design.trust_policy is configured."
        )
    if isinstance(state_transition, ForestFieldTransition):
        _validate_forest_transition_state(state_transition, initial_state)

    sdf_host = _validate_real_1d_array(initial_sdf, "initial_sdf", design.master_count)
    current_sdf = jnp.asarray(sdf_host, dtype=jnp.float64)
    if initial_phi_interior is None:
        current_phi = design.sdf_indicator(current_sdf).astype(jnp.float64)
    else:
        phi_host = _validate_unit_interval_array(
            initial_phi_interior, "initial_phi_interior", design.sample_count
        )
        current_phi = jnp.asarray(phi_host, dtype=jnp.float64)

    current_sens = design.split_sensitivities(
        current_sdf,
        current_phi,
        initial_state,
        args=args,
        linear_policy=linear_policy,
    )
    current_full_sdf = design.realize_full_sdf(current_sdf)
    current_mesh = (
        None
        if surface_extractor is None
        else _extract_surface(
            surface_extractor, current_full_sdf, design.reference_coordinates
        )
    )
    loop_state = _OuterLoopState(
        sdf=current_sdf,
        full_sdf=current_full_sdf,
        phi=current_phi,
        sens=current_sens,
        mesh=current_mesh,
        step_size=current_step_size,
        transition_applied=False,
    )
    history: list[ImplicitDesignStepEvidence] = []

    for step_idx in range(step_count):
        loop_state, step_evidence = _execute_design_step(
            design,
            loop_state,
            step_idx,
            reinitializer=reinitializer,
            surface_extractor=surface_extractor,
            resolution_auditor=resolution_auditor,
            state_transition=state_transition,
            linear_policy=linear_policy,
            args=args,
        )
        history.append(step_evidence)

    final_state, state_acceptance, adjoint_evidence = _certify_final_design(
        design, loop_state.sdf, loop_state.phi, loop_state.sens, initial_state, args
    )
    final_full_sdf = design.realize_full_sdf(loop_state.sdf)
    physical_density = design.effective_density(loop_state.sdf, loop_state.phi)
    state_problem = design._build_state_design_problem(
        full_space=False,
        sdf_bounds=None,
        phi_bounds=None,
    )
    final_objective, _ = state_problem.value(
        final_state, (loop_state.sdf, loop_state.phi), args
    )
    final_volume = design.volume_ratio(loop_state.sdf, loop_state.phi)
    accepted = state_acceptance.accepted & adjoint_evidence.accepted
    return ImplicitShapeTopologyResult(
        final_sdf=loop_state.sdf,
        final_full_sdf=final_full_sdf,
        final_phi_interior=loop_state.phi,
        physical_density=physical_density,
        state=final_state,
        objective=jnp.asarray(final_objective, dtype=jnp.float64),
        volume_ratio=jnp.asarray(final_volume, dtype=jnp.float64),
        state_acceptance=state_acceptance,
        adjoint_evidence=adjoint_evidence,
        step_history=tuple(history),
        accepted=accepted,
        mode=design.mode,
        problem_id=design.problem_id,
    )


__all__ = [
    "HiddenPhiNucleationPolicy",
    "ImplicitDesignMode",
    "ImplicitDesignStepEvidence",
    "ImplicitShapeTopologyDesign",
    "ImplicitShapeTopologyResult",
    "ImplicitSplitSensitivities",
    "solve_implicit_shape_topology",
]
