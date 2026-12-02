#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.linalg as la
from phydrax.typing import PyTree

from ..._differentiation import BranchDifferentiationPolicy
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum, compensated_sum_chunks
from ..._precision import PrecisionEvidenceEnvelope
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState
from .._conservation_boundary import PrescribedNormalFluxBoundary, SourceFunction
from ._boundary import FiniteVolumeBoundarySet
from ._closure import AbstractFaceClosurePlan, FaceFluxContext
from ._entropy import (
    _evaluate_finite_volume_entropy_diagnostics,
    FiniteVolumeEntropyDiagnostics,
)
from ._halo import (
    _padded_axis_widths,
    FiniteVolumeHaloPlan,
    PreparedFiniteVolumeHaloPlan,
)
from ._high_resolution import (
    CharacteristicReconstructionPlan,
    HighResolutionReconstructionPlan,
    NonuniformWENOReconstructionPlan,
)
from ._mapped import MappedFiniteVolumeDiscretization
from ._precision import FiniteVolumePrecisionPolicy
from ._reconstruction import (
    AbstractFaceReconstructionPlan,
    KappaReconstruction,
    MUSCLReconstruction,
    PiecewiseConstantReconstruction,
    reconstruct_ghosted_axis,
)
from ._riemann import AbstractArbitraryNormalNumericalFluxPlan, AbstractNumericalFluxPlan
from ._shallow_water import (
    PreparedShallowWaterBathymetry,
    reconstruct_shallow_water_faces,
    shallow_water_observables,
    ShallowWaterBalancedFaceResult,
    ShallowWaterBathymetryPlan,
    ShallowWaterHydrostaticHLLPlan,
    ShallowWaterObservables,
)
from ._structured import FiniteVolumeDiscretization
from ._viscous import ViscousFluxPlan
from ._wave import AbstractWavePropagationPlan, WaveFamilyLimiterPlan
from ._weno import WENOReconstructionPlan


if TYPE_CHECKING:
    from ...equations import ConvexEntropyPair


FiniteVolumeReconstruction = (
    AbstractFaceReconstructionPlan
    | HighResolutionReconstructionPlan
    | NonuniformWENOReconstructionPlan
    | CharacteristicReconstructionPlan
    | WENOReconstructionPlan
)


class ConvexStateLimiterPlan(StrictModule, NonTrainableState):
    """Scale face states toward admissible cell averages by fixed bisection."""

    iterations: int = eqx.field(static=True)
    limiter_id: str = eqx.field(static=True)

    def __init__(self, iterations: int = 32, /) -> None:
        iterations_ = int(iterations)
        if iterations_ <= 0:
            raise ValueError("State-limiter iterations must be positive.")
        self.iterations = iterations_
        self.limiter_id = canonical_fingerprint(
            {"kind": "convex-state-limiter", "iterations": iterations_}
        )

    def limit(self, system: Any, average: Array, face: Array, /) -> Array:
        average_ = eqx.error_if(
            jnp.asarray(average),
            jnp.any(~system.admissible(average)),
            "Finite-volume cell average is not admissible.",
        )
        direction = jnp.asarray(face) - average_

        def body(_: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            lower, upper = bounds
            midpoint = 0.5 * (lower + upper)
            candidate = average_ + midpoint[..., None] * direction
            valid = system.admissible(candidate)
            return jnp.where(valid, midpoint, lower), jnp.where(valid, upper, midpoint)

        lower, _ = jax.lax.fori_loop(
            0,
            self.iterations,
            body,
            (
                jnp.zeros(average_.shape[:-1], dtype=average_.dtype),
                jnp.ones(average_.shape[:-1], dtype=average_.dtype),
            ),
        )
        return average_ + lower[..., None] * direction


class FiniteVolumeMethodPlan(StrictModule):
    """Validated composition of reconstruction and one interface method."""

    reconstruction: FiniteVolumeReconstruction
    interface_solver: (
        AbstractNumericalFluxPlan
        | AbstractWavePropagationPlan
        | ShallowWaterHydrostaticHLLPlan
    )
    positivity: ConvexStateLimiterPlan | None
    wave_limiter: WaveFamilyLimiterPlan | None
    viscous: ViscousFluxPlan | None
    closure: AbstractFaceClosurePlan | None
    differentiability: BranchDifferentiationPolicy = eqx.field(static=True)
    method_id: str = eqx.field(static=True)

    def __init__(
        self,
        reconstruction: AbstractFaceReconstructionPlan
        | HighResolutionReconstructionPlan
        | NonuniformWENOReconstructionPlan
        | CharacteristicReconstructionPlan
        | WENOReconstructionPlan,
        interface_solver: (
            AbstractNumericalFluxPlan
            | AbstractWavePropagationPlan
            | ShallowWaterHydrostaticHLLPlan
        ),
        /,
        *,
        positivity: ConvexStateLimiterPlan | None = None,
        wave_limiter: WaveFamilyLimiterPlan | None = None,
        viscous: ViscousFluxPlan | None = None,
        closure: AbstractFaceClosurePlan | None = None,
        differentiability: BranchDifferentiationPolicy = (
            BranchDifferentiationPolicy.BRANCHWISE
        ),
    ) -> None:
        if not isinstance(differentiability, BranchDifferentiationPolicy):
            raise TypeError("differentiability must be a BranchDifferentiationPolicy.")
        match differentiability:
            case (
                BranchDifferentiationPolicy.SMOOTH
                | BranchDifferentiationPolicy.BRANCHWISE
                | BranchDifferentiationPolicy.SMOOTH_SURROGATE
                | BranchDifferentiationPolicy.UNSUPPORTED
            ):
                pass
            case _:
                raise ValueError(
                    "FiniteVolumeMethodPlan supports SMOOTH, BRANCHWISE, "
                    "SMOOTH_SURROGATE, or UNSUPPORTED; got "
                    f"{differentiability.name}."
                )
        if not isinstance(
            reconstruction,
            (
                AbstractFaceReconstructionPlan,
                HighResolutionReconstructionPlan,
                NonuniformWENOReconstructionPlan,
                CharacteristicReconstructionPlan,
                WENOReconstructionPlan,
            ),
        ):
            raise TypeError("Unsupported finite-volume reconstruction plan.")
        if not isinstance(
            interface_solver,
            (
                AbstractNumericalFluxPlan,
                AbstractWavePropagationPlan,
                ShallowWaterHydrostaticHLLPlan,
            ),
        ):
            raise TypeError("Unsupported finite-volume interface solver.")
        if positivity is not None and not isinstance(positivity, ConvexStateLimiterPlan):
            raise TypeError("positivity must be ConvexStateLimiterPlan or None.")
        if wave_limiter is not None and not isinstance(
            wave_limiter, WaveFamilyLimiterPlan
        ):
            raise TypeError("wave_limiter must be WaveFamilyLimiterPlan or None.")
        if wave_limiter is not None and not isinstance(
            interface_solver, AbstractWavePropagationPlan
        ):
            raise ValueError(
                "Wave limiting requires a wave-propagation interface solver."
            )
        if isinstance(interface_solver, ShallowWaterHydrostaticHLLPlan):
            if positivity is not None:
                raise ValueError(
                    "Hydrostatic shallow water owns stage positivity; face-state positivity must be omitted."
                )
            if wave_limiter is not None:
                raise ValueError(
                    "Hydrostatic shallow water does not accept a wave limiter."
                )
            if viscous is not None or closure is not None:
                raise ValueError(
                    "Initial hydrostatic shallow water does not support viscous or learned face closures."
                )
            match differentiability:
                case BranchDifferentiationPolicy.BRANCHWISE:
                    pass
                case _:
                    raise ValueError(
                        "FiniteVolumeMethodPlan with hydrostatic shallow water "
                        f"supports BRANCHWISE; got {differentiability.name}."
                    )
        if viscous is not None and not isinstance(viscous, ViscousFluxPlan):
            raise TypeError("viscous must be ViscousFluxPlan or None.")
        if closure is not None and not isinstance(closure, AbstractFaceClosurePlan):
            raise TypeError("closure must be an AbstractFaceClosurePlan or None.")
        if closure is not None and isinstance(
            interface_solver, AbstractWavePropagationPlan
        ):
            raise ValueError(
                "Learned face closures require a numerical-flux interface solver; "
                "wave-propagation residuals do not apply closures."
            )
        if isinstance(interface_solver, AbstractNumericalFluxPlan):
            interface_id = interface_solver.flux_id
        elif isinstance(interface_solver, AbstractWavePropagationPlan):
            interface_id = interface_solver.wave_plan_id
        else:
            interface_id = interface_solver.plan_id
        reconstruction_id = reconstruction.plan_id
        self.reconstruction = reconstruction
        self.interface_solver = interface_solver
        self.positivity = positivity
        self.wave_limiter = wave_limiter
        self.viscous = viscous
        self.closure = closure
        self.differentiability = differentiability
        self.method_id = canonical_fingerprint(
            {
                "kind": "finite-volume-method",
                "reconstruction": reconstruction_id,
                "interface": interface_id,
                "positivity": None if positivity is None else positivity.limiter_id,
                "wave_limiter": None if wave_limiter is None else wave_limiter.limiter_id,
                "viscous": None if viscous is None else viscous.plan_id,
                "closure": None if closure is None else closure.closure_id,
                "differentiability": differentiability.value,
            }
        )


def _primitive_bounds_valid(system: Any, primitive: Array, /) -> Array:
    from ...equations._gas_dynamics import (
        HomogeneousMixtureCompressibleNavierStokesSystem,
        HomogeneousMixtureEulerSystem,
    )
    from ...equations._hyperbolic_systems import (
        CompressibleNavierStokesSystem,
        EulerSystem,
    )
    from ...equations._spalart_allmaras import SpalartAllmarasCompressibleSystem

    finite = jnp.all(jnp.isfinite(primitive), axis=-1)
    if isinstance(system, (EulerSystem, CompressibleNavierStokesSystem)):
        return finite & (primitive[..., 0] > 0.0) & (primitive[..., -1] > 0.0)
    if isinstance(
        system,
        (
            HomogeneousMixtureEulerSystem,
            HomogeneousMixtureCompressibleNavierStokesSystem,
            SpalartAllmarasCompressibleSystem,
        ),
    ):
        species = primitive[..., : system.species_count]
        temperature = primitive[..., system.energy_index]
        thermo_plan = system.thermodynamics
        t_min = jnp.asarray(
            thermo_plan.thermodynamics.minimum_temperature, dtype=primitive.dtype
        )
        t_max = jnp.asarray(
            thermo_plan.thermodynamics.maximum_temperature, dtype=primitive.dtype
        )
        valid = (
            finite
            & jnp.all(species >= 0.0, axis=-1)
            & (jnp.sum(species, axis=-1) > 0.0)
            & (temperature > t_min)
            & (temperature < t_max)
        )
        if (
            isinstance(system, HomogeneousMixtureCompressibleNavierStokesSystem)
            and system.transports_sgs_kinetic_energy
        ):
            valid = valid & (primitive[..., system.sgs_kinetic_energy_index] >= 0.0)
        return valid
    return finite


def _limit_primitive_trace(
    system: Any,
    average_primitive: Array,
    face_primitive: Array,
    iterations: int,
    /,
) -> Array:
    direction = face_primitive - average_primitive

    def _body(_: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lower, upper = bounds
        midpoint = 0.5 * (lower + upper)
        candidate = average_primitive + midpoint[..., None] * direction
        bounds_ok = _primitive_bounds_valid(system, candidate)
        safe_candidate = jnp.where(bounds_ok[..., None], candidate, average_primitive)
        valid = bounds_ok & system.admissible(
            system.primitive_to_conserved(safe_candidate)
        )
        return jnp.where(valid, midpoint, lower), jnp.where(valid, upper, midpoint)

    lower, _ = jax.lax.fori_loop(
        0,
        iterations,
        _body,
        (
            jnp.zeros(average_primitive.shape[:-1], dtype=average_primitive.dtype),
            jnp.ones(average_primitive.shape[:-1], dtype=average_primitive.dtype),
        ),
    )
    return average_primitive + lower[..., None] * direction


def reconstruct_cartesian_ghosted_axis(
    method: FiniteVolumeMethodPlan,
    system: Any,
    precision: FiniteVolumePrecisionPolicy,
    ghosted_state: ArrayLike,
    array_axis: int,
    /,
    *,
    reconstruction: FiniteVolumeReconstruction,
    interior_cell_count: int,
    ghost_depth: int,
    periodic: bool,
    axis_coordinates: ArrayLike,
    cell_widths: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Apply the canonical FV reconstruction kernel to prepared ghost cells.

    `reconstruction` is the axis-prepared plan (for nonuniform WENO, the plan
    whose edges include this axis's ghost cells); `method` supplies positivity.
    """
    values = precision.reconstruction(ghosted_state)
    coords = precision.reconstruction(axis_coordinates)
    widths = None if cell_widths is None else precision.reconstruction(cell_widths)
    use_primitive = (
        isinstance(reconstruction, (MUSCLReconstruction, KappaReconstruction))
        and reconstruction.variable_space == "primitive"
    )
    reconstruct_input = system.conserved_to_primitive(values) if use_primitive else values
    left, right = reconstruct_ghosted_axis(
        reconstruction,
        reconstruct_input,
        array_axis,
        interior_cell_count=interior_cell_count,
        ghost_depth=ghost_depth,
        periodic=periodic,
        axis_coordinates=coords,
        cell_widths=widths,
    )
    if use_primitive:
        if method.positivity is not None:
            avg_prim = reconstruct_ghosted_axis(
                PiecewiseConstantReconstruction(),
                reconstruct_input,
                array_axis,
                interior_cell_count=interior_cell_count,
                ghost_depth=ghost_depth,
                periodic=periodic,
                axis_coordinates=coords,
                cell_widths=widths,
            )
            left = _limit_primitive_trace(
                system, avg_prim[0], left, method.positivity.iterations
            )
            right = _limit_primitive_trace(
                system, avg_prim[1], right, method.positivity.iterations
            )
        left = system.primitive_to_conserved(left)
        right = system.primitive_to_conserved(right)
    if method.positivity is not None:
        averages = reconstruct_ghosted_axis(
            PiecewiseConstantReconstruction(),
            values,
            array_axis,
            interior_cell_count=interior_cell_count,
            ghost_depth=ghost_depth,
            periodic=periodic,
            axis_coordinates=coords,
            cell_widths=widths,
        )
        left = method.positivity.limit(system, averages[0], left)
        right = method.positivity.limit(system, averages[1], right)
    return precision.reconstruction(left), precision.reconstruction(right)


def evaluate_cartesian_numerical_flux(
    method: FiniteVolumeMethodPlan,
    system: Any,
    precision: FiniteVolumePrecisionPolicy,
    left: ArrayLike,
    right: ArrayLike,
    axis: int,
    args: Any = None,
    /,
    *,
    face_measure: ArrayLike,
    geometry_id: str,
    active: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Evaluate the shared Cartesian numerical-flux and closure kernel.

    The baseline is the axis `face_flux`; a closure sees the stationary context
    of normal `+e_axis`, `face_measure` and the support mask `active` (both
    broadcast over the face batch), and the geometry identity `geometry_id`.
    """
    if not isinstance(method.interface_solver, AbstractNumericalFluxPlan):
        raise TypeError(
            "Cartesian finite-volume fluxes require a numerical-flux interface solver."
        )
    left_ = precision.flux(left)
    right_ = precision.flux(right)
    result = method.interface_solver.face_flux(system, left_, right_, int(axis), args)
    normal_flux = result.normal_flux
    if method.closure is not None:
        batch = left_.shape[:-1]
        context = FaceFluxContext.cartesian(
            int(axis),
            system.dimension,
            jnp.broadcast_to(precision.flux(face_measure), batch),
            geometry_id=geometry_id,
            active=None if active is None else jnp.broadcast_to(active, batch),
        )
        normal_flux = method.closure.apply(
            system, left_, right_, normal_flux, context, args
        )
    return precision.flux(normal_flux), precision.decision(result.max_speed)


class FiniteVolumeBoundaryTrace(StrictModule):
    """One reconstructed boundary face set in fluid-outward orientation."""

    interior_state: Array
    exterior_state: Array
    face_coordinates: Array
    outward_normal: Array
    face_measure: Array
    outward_inviscid_flux: Array
    outward_diffusive_flux: Array
    outward_total_flux: Array
    max_wave_speed: Array
    axis: int = eqx.field(static=True)
    side: str = eqx.field(static=True)


class FiniteVolumeResidualDiagnostics(StrictModule):
    """Observable flux, signal-speed, global-balance, and entropy evidence."""

    normal_fluxes: tuple[Array, ...]
    inviscid_normal_fluxes: tuple[Array, ...]
    diffusive_normal_fluxes: tuple[Array, ...]
    signal_speeds: tuple[Array, ...]
    boundary_outward_flux: Array
    source_integral: Array
    diffusive_source_integral: Array
    bed_source_integral: Array
    conservation_defect: Array
    maximum_rate: Array
    precision_evidence: PrecisionEvidenceEnvelope
    entropy: FiniteVolumeEntropyDiagnostics | None


def _cartesian_residual_balance(
    plan: PreparedFiniteVolumeDynamics,
    source: Array,
    diffusive_source: Array,
    bed_source: Array,
    residual: Array,
    boundary_chunks: tuple[Array, ...],
    boundary_flux: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Reduce the signed conservation ledger in its fixed chunk order."""
    self = plan
    spatial_axes = tuple(range(len(self.discretization.cell_shape)))
    total_source = self.precision.reduction(source) + self.precision.reduction(
        diffusive_source
    )
    source_terms = self.precision.reduction(
        self.effective_volumes[..., None] * total_source
    )
    diffusive_source_terms = self.precision.reduction(
        self.effective_volumes[..., None] * diffusive_source
    )
    change_terms = self.precision.reduction(self.effective_volumes[..., None] * residual)
    source_integral = compensated_sum(source_terms, axis=spatial_axes)
    diffusive_source_integral = compensated_sum(diffusive_source_terms, axis=spatial_axes)
    balance_chunks = (change_terms, -source_terms) + boundary_chunks
    bed_source_terms = self.precision.reduction(
        self.effective_volumes[..., None] * bed_source
    )
    bed_source_integral = compensated_sum(bed_source_terms, axis=spatial_axes)
    balance_chunks = balance_chunks + (-bed_source_terms,)
    conservative_interface = isinstance(
        self.method.interface_solver,
        (AbstractNumericalFluxPlan, ShallowWaterHydrostaticHLLPlan),
    )
    defect = (
        compensated_sum_chunks(balance_chunks, output_ndim=1)
        if conservative_interface
        else boundary_flux
    )
    return source_integral, diffusive_source_integral, bed_source_integral, defect


def _resolve_cartesian_bathymetry(
    method: FiniteVolumeMethodPlan,
    discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
    capacity: ArrayLike | None,
    bathymetry: ArrayLike
    | ShallowWaterBathymetryPlan
    | PreparedShallowWaterBathymetry
    | None,
    precision_: FiniteVolumePrecisionPolicy,
    /,
) -> PreparedShallowWaterBathymetry | None:
    """Bind an admitted hydrostatic bed to the exact geometry and precision."""
    if isinstance(method.interface_solver, ShallowWaterHydrostaticHLLPlan):
        if capacity is not None:
            raise ValueError(
                "Initial hydrostatic shallow water does not support capacity fields."
            )
        if bathymetry is None:
            raise ValueError("Hydrostatic shallow water requires a bathymetry field.")
        if isinstance(bathymetry, ShallowWaterBathymetryPlan):
            bathymetry_ = bathymetry.prepare(discretization, precision=precision_)
        elif isinstance(bathymetry, PreparedShallowWaterBathymetry):
            if (
                bathymetry.geometry_id != discretization.prepared_id
                or bathymetry.precision_id != precision_.policy_id
            ):
                raise ValueError(
                    "Prepared bathymetry belongs to different geometry/precision."
                )
            bathymetry_ = bathymetry
        else:
            bathymetry_ = PreparedShallowWaterBathymetry(
                bathymetry,
                discretization.cell_shape,
                geometry_id=discretization.prepared_id,
                precision_id=precision_.policy_id,
                dtype=precision_.reconstruction_dtype,
            )
    else:
        if bathymetry is not None:
            raise ValueError("Bathymetry requires hydrostatic shallow-water dynamics.")
        bathymetry_ = None
    return bathymetry_


class PreparedFiniteVolumeDynamics(StrictModule):
    """Pure structured finite-volume semidiscretization."""

    system: Any
    discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization
    method: FiniteVolumeMethodPlan
    boundaries: FiniteVolumeBoundarySet
    halo: PreparedFiniteVolumeHaloPlan
    capacity: Array = fixed_field()
    bathymetry: PreparedShallowWaterBathymetry | None
    axis_reconstructions: tuple[FiniteVolumeReconstruction, ...]
    precision: FiniteVolumePrecisionPolicy
    entropy_pair: ConvexEntropyPair | None
    source: SourceFunction | None = eqx.field(static=True)
    source_id: str | None = eqx.field(static=True)
    dynamics_id: str = eqx.field(static=True)

    def __init__(
        self,
        system: Any,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        method: FiniteVolumeMethodPlan,
        boundaries: FiniteVolumeBoundarySet,
        /,
        *,
        capacity: ArrayLike | None = None,
        bathymetry: (
            ArrayLike | ShallowWaterBathymetryPlan | PreparedShallowWaterBathymetry | None
        ) = None,
        source: SourceFunction | None = None,
        source_id: str | None = None,
        precision: FiniteVolumePrecisionPolicy | None = None,
        entropy_pair: ConvexEntropyPair | None = None,
    ) -> None:
        if not isinstance(
            discretization,
            (FiniteVolumeDiscretization, MappedFiniteVolumeDiscretization),
        ):
            raise TypeError("discretization must be prepared finite-volume geometry.")
        if not isinstance(method, FiniteVolumeMethodPlan):
            raise TypeError("method must be a FiniteVolumeMethodPlan.")
        if (
            isinstance(discretization, MappedFiniteVolumeDiscretization)
            and isinstance(method.interface_solver, AbstractNumericalFluxPlan)
            and not isinstance(
                method.interface_solver, AbstractArbitraryNormalNumericalFluxPlan
            )
        ):
            raise ValueError(
                "Mapped finite volumes require an arbitrary-normal numerical flux; "
                f"{type(method.interface_solver).__name__} evaluates Cartesian axes only."
            )
        if method.closure is not None:
            method.closure.admit_system(system)
        if not isinstance(boundaries, FiniteVolumeBoundarySet):
            raise TypeError("boundaries must be a FiniteVolumeBoundarySet.")
        if boundaries.axis_names != discretization.grid.axis_names:
            raise ValueError("Boundary axes must match the finite-volume grid.")
        if system.dimension != len(discretization.cell_shape):
            raise ValueError("Conservation-system dimension must match the grid.")
        if system.component_count != discretization.component_count:
            raise ValueError("System and finite-volume component counts must match.")
        if entropy_pair is not None:
            from ...equations import ConvexEntropyPair

            if not isinstance(entropy_pair, ConvexEntropyPair):
                raise TypeError("entropy_pair must be a ConvexEntropyPair or None.")
            if entropy_pair.system.system_id != system.system_id:
                raise ValueError(
                    "entropy_pair must target the prepared conservation system."
                )
            if entropy_pair.component_count != system.component_count:
                raise ValueError("entropy_pair component count must match the system.")
            if entropy_pair.dimension != system.dimension:
                raise ValueError("entropy_pair dimension must match the system.")
            if method.viscous is not None:
                raise ValueError(
                    "Entropy pair diagnostics are unsupported with viscous "
                    "finite-volume fluxes until viscous entropy production is "
                    "represented separately."
                )
            if not isinstance(method.interface_solver, AbstractNumericalFluxPlan):
                raise ValueError(
                    "Entropy pair diagnostics require a numerical flux interface solver."
                )
        for axis, structured_axis in enumerate(discretization.grid.structured_axes):
            pair = boundaries.pairs[axis]
            if structured_axis.periodic and pair is not None:
                raise ValueError("Periodic axes cannot declare physical boundary pairs.")
            if not structured_axis.periodic and pair is None:
                raise ValueError("Every bounded axis requires a boundary pair.")
        if isinstance(method.interface_solver, ShallowWaterHydrostaticHLLPlan):
            for pair in boundaries.pairs:
                if pair is not None and (
                    isinstance(pair.lower, PrescribedNormalFluxBoundary)
                    or isinstance(pair.upper, PrescribedNormalFluxBoundary)
                ):
                    raise ValueError(
                        "Hydrostatic shallow water does not support prescribed normal-flux boundaries."
                    )
        precision_ = (
            FiniteVolumePrecisionPolicy(jnp.dtype(discretization.cell_volumes.dtype).name)
            if precision is None
            else precision
        )
        if not isinstance(precision_, FiniteVolumePrecisionPolicy):
            raise TypeError("precision must be a FiniteVolumePrecisionPolicy.")
        capacity_ = precision_.reduction(
            jnp.ones(discretization.cell_shape) if capacity is None else capacity
        )
        if capacity_.shape != discretization.cell_shape:
            raise ValueError("capacity must match the finite-volume cell shape.")
        capacity_ = eqx.error_if(
            capacity_,
            jnp.any(~jnp.isfinite(capacity_) | (capacity_ <= 0.0)),
            "Finite-volume capacity must be finite and positive.",
        )
        bathymetry_ = _resolve_cartesian_bathymetry(
            method, discretization, capacity, bathymetry, precision_
        )
        if source is not None and not callable(source):
            raise TypeError("source must be callable or None.")
        source_identifier = None if source_id is None else str(source_id)
        if (source is None) != (source_identifier is None) or source_identifier == "":
            raise ValueError(
                "A source callable requires exactly one non-empty source_id."
            )
        halo = FiniteVolumeHaloPlan(
            discretization, method.reconstruction, boundaries
        ).prepare()
        if isinstance(method.reconstruction, NonuniformWENOReconstructionPlan):
            prepared_reconstructions = []
            for axis, structured_axis in enumerate(discretization.grid.structured_axes):
                edges = np.asarray(method.reconstruction.cell_edges)
                if edges.size != discretization.cell_shape[axis] + 1:
                    raise ValueError(
                        "Nonuniform WENO edges must match each prepared axis."
                    )
                depth = halo.depth_by_axis[axis]
                widths = np.diff(edges)
                if structured_axis.periodic:
                    period = edges[-1] - edges[0]
                    lower_edges = edges[-(depth + 1) : -1] - period
                    upper_edges = edges[1 : depth + 1] + period
                else:
                    lower_edges = edges[0] - np.cumsum(widths[:depth])[::-1]
                    upper_edges = edges[-1] + np.cumsum(widths[-depth:][::-1])
                ghost_edges = np.concatenate((lower_edges, edges, upper_edges))
                prepared_reconstructions.append(
                    NonuniformWENOReconstructionPlan(
                        ghost_edges,
                        method=method.reconstruction.method,
                        epsilon=method.reconstruction.epsilon,
                        power=method.reconstruction.power,
                        cutoff=method.reconstruction.cutoff,
                    )
                )
            axis_reconstructions = tuple(prepared_reconstructions)
        else:
            axis_reconstructions = (method.reconstruction,) * len(
                discretization.cell_shape
            )
        self.system = system
        self.discretization = discretization
        self.method = method
        self.boundaries = boundaries
        self.halo = halo
        self.capacity = capacity_
        self.bathymetry = bathymetry_
        self.axis_reconstructions = axis_reconstructions
        self.precision = precision_
        self.source = source
        self.source_id = source_identifier
        self.entropy_pair = entropy_pair
        self.dynamics_id = canonical_fingerprint(
            {
                "kind": "prepared-finite-volume-dynamics",
                "system": system.system_id,
                "discretization": discretization.prepared_id,
                "method": method.method_id,
                "boundaries": boundaries.boundary_set_id,
                "halo": halo.prepared_id,
                "axis_reconstructions": [
                    reconstruction.plan_id for reconstruction in axis_reconstructions
                ],
                "capacity": array_tree_fingerprint(np.asarray(capacity_)),
                "bathymetry": (
                    None
                    if bathymetry_ is None
                    else (
                        bathymetry_.bed_id
                        if isinstance(bathymetry_, PreparedShallowWaterBathymetry)
                        else array_tree_fingerprint(np.asarray(bathymetry_))
                    )
                ),
                "precision": precision_.policy_id,
                "entropy_pair": None if entropy_pair is None else entropy_pair.pair_id,
                "source": source_identifier,
            }
        )

    @property
    def effective_volumes(self) -> Array:
        return self.precision.reduction(
            self.discretization.cell_volumes
        ) * self.precision.reduction(self.capacity)

    def with_discretization(
        self,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        /,
    ) -> "PreparedFiniteVolumeDynamics":
        """Atomically rebind geometry on dynamics and halo plan purely in JAX."""
        if not isinstance(
            discretization,
            (FiniteVolumeDiscretization, MappedFiniteVolumeDiscretization),
        ):
            raise TypeError("discretization must be prepared finite-volume geometry.")
        if discretization.cell_shape != self.discretization.cell_shape:
            raise ValueError("Updated discretization must preserve cell_shape.")
        if discretization.component_count != self.discretization.component_count:
            raise ValueError("Updated discretization must preserve component_count.")
        if discretization.grid.axis_names != self.discretization.grid.axis_names:
            raise ValueError("Updated discretization must preserve grid axis_names.")
        current_periodic = tuple(
            axis.periodic for axis in self.discretization.grid.structured_axes
        )
        updated_periodic = tuple(
            axis.periodic for axis in discretization.grid.structured_axes
        )
        if updated_periodic != current_periodic:
            raise ValueError("Updated discretization must preserve axis periodicity.")
        if (
            isinstance(discretization, MappedFiniteVolumeDiscretization)
            and isinstance(self.method.interface_solver, AbstractNumericalFluxPlan)
            and not isinstance(
                self.method.interface_solver, AbstractArbitraryNormalNumericalFluxPlan
            )
        ):
            raise ValueError(
                "Mapped finite volumes require an arbitrary-normal numerical flux; "
                f"{type(self.method.interface_solver).__name__} evaluates Cartesian axes only."
            )
        if isinstance(self.method.reconstruction, NonuniformWENOReconstructionPlan):
            raise ValueError(
                "with_discretization does not support NonuniformWENOReconstructionPlan "
                "because its reconstruction weights are bound to the original cell edges."
            )
        if self.bathymetry is not None:
            raise ValueError(
                "with_discretization does not support prepared shallow-water bathymetry "
                "bound to the original discretization."
            )
        return eqx.tree_at(
            lambda item: (item.discretization, item.halo.plan.discretization),
            self,
            (discretization, discretization),
        )

    def shallow_water_observables(self, state: ArrayLike, /) -> ShallowWaterObservables:
        solver = self.method.interface_solver
        if not isinstance(solver, ShallowWaterHydrostaticHLLPlan):
            raise TypeError(
                "Shallow-water observables require hydrostatic shallow-water dynamics."
            )
        if not isinstance(self.bathymetry, PreparedShallowWaterBathymetry):
            raise TypeError("Shallow-water observables require prepared bathymetry.")
        value = jnp.asarray(state)
        self.precision.validate_state(value)
        return shallow_water_observables(
            self.system,
            value,
            self.bathymetry,
            solver.wet_dry,
        )

    def _boundary_states(
        self,
        time: Array,
        state: Array,
        axis: int,
        args: Any,
        /,
    ) -> tuple[Array | None, Array | None]:
        return self.halo.boundary_states(
            self.system,
            self.precision.decision(time),
            self.precision.reconstruction(state),
            axis,
            args,
        )

    def _reconstruct(
        self,
        time: Array,
        state: Array,
        axis: int,
        args: Any,
        /,
    ) -> tuple[Array, Array]:
        time = self.precision.decision(time)
        state = self.precision.reconstruction(state)
        structured_axis = self.discretization.grid.structured_axes[axis]
        periodic = structured_axis.periodic
        ghosted = self.halo.materialize_axis(self.system, time, state, axis, args)
        return reconstruct_cartesian_ghosted_axis(
            self.method,
            self.system,
            self.precision,
            ghosted.values,
            axis,
            reconstruction=self.axis_reconstructions[axis],
            interior_cell_count=self.discretization.cell_shape[axis],
            ghost_depth=ghosted.depth,
            periodic=periodic,
            axis_coordinates=ghosted.axis_coordinates,
            cell_widths=_padded_axis_widths(structured_axis, ghosted.depth),
        )

    def _reconstruct_balanced(
        self,
        time: Array,
        state: Array,
        axis: int,
        args: Any,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        solver = self.method.interface_solver
        if not isinstance(solver, ShallowWaterHydrostaticHLLPlan):
            raise TypeError(
                "Balanced shallow-water reconstruction requires its hydrostatic plan."
            )
        if not isinstance(self.bathymetry, PreparedShallowWaterBathymetry):
            raise TypeError(
                "Balanced shallow-water reconstruction requires prepared bathymetry."
            )
        time_ = self.precision.decision(time)
        value = self.precision.reconstruction(state)
        structured_axis = self.discretization.grid.structured_axes[axis]
        periodic = structured_axis.periodic
        ghosted = self.halo.materialize_axis(self.system, time_, value, axis, args)
        ghosted_bed = self.bathymetry.ghost_axis(axis, ghosted.depth, periodic=periodic)
        left, right, bed_left, bed_right = reconstruct_shallow_water_faces(
            self.axis_reconstructions[axis],
            self.system,
            solver.wet_dry,
            ghosted.values,
            ghosted_bed,
            axis,
            interior_cell_count=self.discretization.cell_shape[axis],
            ghost_depth=ghosted.depth,
            periodic=periodic,
            axis_coordinates=self.precision.reconstruction(ghosted.axis_coordinates),
            cell_widths=self.precision.reconstruction(
                _padded_axis_widths(structured_axis, ghosted.depth)
            ),
        )
        return (
            self.precision.reconstruction(left),
            self.precision.reconstruction(right),
            self.precision.reconstruction(bed_left),
            self.precision.reconstruction(bed_right),
        )

    def balanced_face_contributions(
        self,
        time: Array,
        state: Array,
        args: Any = None,
        /,
    ) -> tuple[ShallowWaterBalancedFaceResult, ...]:
        solver = self.method.interface_solver
        if not isinstance(solver, ShallowWaterHydrostaticHLLPlan):
            raise TypeError(
                "Balanced face contributions require hydrostatic shallow water."
            )
        value = jnp.asarray(state)
        if value.shape != self.discretization.state_shape:
            raise ValueError(
                f"Finite-volume state must have shape {self.discretization.state_shape}."
            )
        self.precision.validate_state(value)
        contributions = []
        for axis in range(len(self.discretization.cell_shape)):
            left, right, bed_left, bed_right = self._reconstruct_balanced(
                time, value, axis, args
            )
            if isinstance(self.discretization, MappedFiniteVolumeDiscretization):
                normal = (
                    self.discretization.face_area_vectors[axis]
                    / self.discretization.face_measures[axis][..., None]
                )
                contribution = solver.normal_face_contribution(
                    self.system,
                    self.precision.flux(left),
                    self.precision.flux(right),
                    self.precision.flux(bed_left),
                    self.precision.flux(bed_right),
                    normal,
                    None,
                    args,
                )
            else:
                contribution = solver.face_contribution(
                    self.system,
                    self.precision.flux(left),
                    self.precision.flux(right),
                    self.precision.flux(bed_left),
                    self.precision.flux(bed_right),
                    axis,
                    args,
                )
            contributions.append(contribution)
        return tuple(contributions)

    def _override_boundary_flux(
        self,
        time: Array,
        state: Array,
        axis: int,
        flux: Array,
        args: Any,
        /,
    ) -> Array:
        flux = self.precision.flux(flux)
        pair = self.boundaries.pairs[axis]
        if pair is None:
            return flux
        output = flux
        if isinstance(pair.lower, PrescribedNormalFluxBoundary):
            interior = jnp.take(state, 0, axis=axis)
            coordinates = jnp.take(self.discretization.face_centers[axis], 0, axis=axis)
            outward = pair.lower.normal_flux(
                time,
                interior,
                coordinates,
                self.discretization.outward_normal(axis, "lower"),
                args,
            )
            index: list[slice | int] = [slice(None)] * output.ndim
            index[axis] = 0
            output = output.at[tuple(index)].set(-outward)
        if isinstance(pair.upper, PrescribedNormalFluxBoundary):
            interior = jnp.take(state, state.shape[axis] - 1, axis=axis)
            coordinates = jnp.take(
                self.discretization.face_centers[axis],
                self.discretization.face_layouts[axis].shape[axis] - 1,
                axis=axis,
            )
            outward = pair.upper.normal_flux(
                time,
                interior,
                coordinates,
                self.discretization.outward_normal(axis, "upper"),
                args,
            )
            index: list[slice | int] = [slice(None)] * output.ndim
            index[axis] = output.shape[axis] - 1
            output = output.at[tuple(index)].set(outward)
        return output

    def _mapped_normal_flux(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: Any,
        /,
    ) -> tuple[Array, Array]:
        # Preparation admits only arbitrary-normal fluxes on mapped geometry.
        solver = self.method.interface_solver
        if not (isinstance(solver, AbstractArbitraryNormalNumericalFluxPlan)):
            raise RuntimeError(
                "Internal invariant failed: isinstance(solver, AbstractArbitraryNormalNumericalFluxPlan)."
            )
        measure = self.discretization.face_measures[axis]
        area_vector = self.discretization.face_area_vectors[axis]
        left_ = self.precision.flux(left)
        right_ = self.precision.flux(right)
        allow_degenerate = (
            isinstance(self.discretization, MappedFiniteVolumeDiscretization)
            and self.discretization.allow_degenerate_faces
        )
        if allow_degenerate:
            nonzero: Array | None = measure > 0.0
            safe_measure = jnp.where(nonzero, measure, jnp.ones_like(measure))
            unit_default = jax.nn.one_hot(
                axis, area_vector.shape[-1], dtype=area_vector.dtype
            )
            normal = self.precision.flux(
                jnp.where(
                    nonzero[..., None],
                    area_vector / safe_measure[..., None],
                    unit_default,
                )
            )
        else:
            nonzero = None
            normal = self.precision.flux(area_vector / measure[..., None])
        result = solver.normal_face_flux(self.system, left_, right_, normal, args)
        normal_flux = result.normal_flux
        max_speed = result.max_speed
        if nonzero is not None:
            normal_flux = jnp.where(
                nonzero[..., None], normal_flux, jnp.zeros_like(normal_flux)
            )
            max_speed = jnp.where(nonzero, max_speed, jnp.zeros_like(max_speed))
        if self.method.closure is not None:
            context = FaceFluxContext(
                normal,
                self.precision.flux(measure),
                geometry_id=self.discretization.prepared_id,
            )
            normal_flux = self.method.closure.apply(
                self.system, left_, right_, normal_flux, context, args
            )
            if nonzero is not None:
                normal_flux = jnp.where(
                    nonzero[..., None], normal_flux, jnp.zeros_like(normal_flux)
                )
        return normal_flux, max_speed

    def face_fluxes(
        self,
        time: Array,
        state: Array,
        args: Any = None,
        /,
    ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        if not isinstance(self.method.interface_solver, AbstractNumericalFluxPlan):
            raise TypeError(
                "Wave-propagation methods do not expose a unique normal flux."
            )
        value = jnp.asarray(state)
        if value.shape != self.discretization.state_shape:
            raise ValueError(
                f"Finite-volume state must have shape {self.discretization.state_shape}."
            )
        self.precision.validate_state(value)
        fluxes = []
        speeds = []
        for axis in range(len(self.discretization.cell_shape)):
            left, right = self._reconstruct(time, value, axis, args)
            if isinstance(self.discretization, MappedFiniteVolumeDiscretization):
                normal_flux, max_speed = self._mapped_normal_flux(left, right, axis, args)
            else:
                normal_flux, max_speed = evaluate_cartesian_numerical_flux(
                    self.method,
                    self.system,
                    self.precision,
                    left,
                    right,
                    axis,
                    args,
                    face_measure=self.discretization.face_measures[axis],
                    geometry_id=self.discretization.prepared_id,
                )
            fluxes.append(
                self.precision.flux(
                    self._override_boundary_flux(
                        time,
                        value,
                        axis,
                        normal_flux,
                        args,
                    )
                )
            )
            speeds.append(self.precision.decision(max_speed))
        return tuple(fluxes), tuple(speeds)

    def boundary_trace(
        self,
        time: Array,
        state: Array,
        axis: int,
        side: str,
        args: Any = None,
        /,
    ) -> FiniteVolumeBoundaryTrace:
        """Return the exact reconstructed and numerical boundary-face data state."""
        axis_ = int(axis)
        if (
            not isinstance(self.method.interface_solver, AbstractNumericalFluxPlan)
            or not 0 <= axis_ < len(self.discretization.cell_shape)
            or side not in ("lower", "upper")
            or self.discretization.grid.structured_axes[axis_].periodic
        ):
            raise ValueError(
                "Boundary traces require a nonperiodic numerical-flux boundary."
            )
        value = jnp.asarray(state)
        left, right = self._reconstruct(time, value, axis_, args)
        face_index = 0 if side == "lower" else left.shape[axis_] - 1
        left_face = jnp.take(left, face_index, axis=axis_)
        right_face = jnp.take(right, face_index, axis=axis_)
        interior = right_face if side == "lower" else left_face
        exterior = left_face if side == "lower" else right_face
        inviscid_fluxes, speeds = self.face_fluxes(time, value, args)
        inviscid = jnp.take(inviscid_fluxes[axis_], face_index, axis=axis_)
        speed = jnp.take(speeds[axis_], face_index, axis=axis_)
        if self.method.viscous is None:
            diffusive = jnp.zeros_like(inviscid)
        else:
            diffusion = self.method.viscous.evaluate(
                self.system,
                time,
                self.precision.flux(value),
                self.discretization,
                self.halo,
                args,
            )
            diffusive = jnp.take(diffusion.face_fluxes[axis_], face_index, axis=axis_)
        sign = -1.0 if side == "lower" else 1.0
        face_coordinates = jnp.take(
            self.discretization.face_centers[axis_], face_index, axis=axis_
        )
        face_measure = jnp.take(
            self.discretization.face_measures[axis_], face_index, axis=axis_
        )
        return FiniteVolumeBoundaryTrace(
            interior,
            exterior,
            face_coordinates,
            self.discretization.outward_normal(axis_, side),
            face_measure,
            sign * inviscid,
            sign * diffusive,
            sign * (inviscid - diffusive),
            speed,
            axis_,
            side,
        )

    def _flux_residual(
        self,
        fluxes: tuple[Array, ...],
        /,
    ) -> Array:
        residual = jnp.zeros(
            self.discretization.state_shape,
            dtype=jnp.dtype(self.precision.reduction_dtype),
        )
        for axis, normal_flux in enumerate(fluxes):
            measure = self.precision.reduction(
                self.discretization.face_measures[axis][..., None]
            )
            integrated = self.precision.reduction(normal_flux) * measure
            if self.discretization.grid.structured_axes[axis].periodic:
                difference = jnp.roll(integrated, -1, axis=axis) - integrated
            else:
                lower_index = [slice(None)] * integrated.ndim
                upper_index = [slice(None)] * integrated.ndim
                lower_index[axis] = slice(0, integrated.shape[axis] - 1)
                upper_index[axis] = slice(1, integrated.shape[axis])
                difference = (
                    integrated[tuple(upper_index)] - integrated[tuple(lower_index)]
                )
            residual = self.precision.reduction(
                residual
                - self.precision.reduction(difference) / self.effective_volumes[..., None]
            )
        return self.precision.storage(residual)

    def _balanced_residual(
        self,
        contributions: tuple[ShallowWaterBalancedFaceResult, ...],
        /,
    ) -> Array:
        if len(contributions) != len(self.discretization.cell_shape):
            raise ValueError(
                "Balanced face contributions must contain one block per axis."
            )
        residual = jnp.zeros(
            self.discretization.state_shape,
            dtype=jnp.dtype(self.precision.reduction_dtype),
        )
        for axis, contribution in enumerate(contributions):
            measure = self.precision.reduction(
                self.discretization.face_measures[axis][..., None]
            )
            left_integrated = self.precision.reduction(contribution.left_flux) * measure
            right_integrated = self.precision.reduction(contribution.right_flux) * measure
            if self.discretization.grid.structured_axes[axis].periodic:
                difference = jnp.roll(left_integrated, -1, axis=axis) - right_integrated
            else:
                lower = [slice(None)] * right_integrated.ndim
                upper = [slice(None)] * left_integrated.ndim
                lower[axis] = slice(0, right_integrated.shape[axis] - 1)
                upper[axis] = slice(1, left_integrated.shape[axis])
                difference = (
                    left_integrated[tuple(upper)] - right_integrated[tuple(lower)]
                )
            residual = self.precision.reduction(
                residual
                - self.precision.reduction(difference) / self.effective_volumes[..., None]
            )
        return self.precision.storage(residual)

    def _balanced_bed_source(
        self,
        contributions: tuple[ShallowWaterBalancedFaceResult, ...],
        /,
    ) -> Array:
        shared = tuple(
            self.precision.flux(contribution.normal_flux)
            for contribution in contributions
        )
        return self.precision.storage(
            self.precision.reduction(self._balanced_residual(contributions))
            - self.precision.reduction(self._flux_residual(shared))
        )

    def _wave_residual(
        self,
        time: Array,
        state: Array,
        args: Any,
        /,
    ) -> tuple[Array, tuple[Array, ...]]:
        solver = self.method.interface_solver
        if not isinstance(solver, AbstractWavePropagationPlan):
            raise TypeError("Wave residual requires a wave-propagation plan.")
        residual = jnp.zeros(
            self.discretization.state_shape,
            dtype=jnp.dtype(self.precision.reduction_dtype),
        )
        speeds = []
        for axis in range(len(self.discretization.cell_shape)):
            left, right = self._reconstruct(time, state, axis, args)
            auxiliary_left = None
            auxiliary_right = None
            decomposition = solver.decompose(
                self.system,
                self.precision.flux(left),
                self.precision.flux(right),
                axis,
                args,
                auxiliary_left=auxiliary_left,
                auxiliary_right=auxiliary_right,
            )
            if self.method.wave_limiter is not None:
                decomposition = self.method.wave_limiter.limit(decomposition, axis)
            speeds.append(
                self.precision.decision(jnp.max(jnp.abs(decomposition.speeds), axis=-1))
            )
            left_fluctuation = self.precision.reduction(decomposition.left_fluctuation)
            right_fluctuation = self.precision.reduction(decomposition.right_fluctuation)
            if self.discretization.grid.structured_axes[axis].periodic:
                cell_fluctuation = right_fluctuation + jnp.roll(
                    left_fluctuation, -1, axis=axis
                )
            else:
                lower_index = [slice(None)] * left_fluctuation.ndim
                upper_index = [slice(None)] * left_fluctuation.ndim
                lower_index[axis] = slice(0, left_fluctuation.shape[axis] - 1)
                upper_index[axis] = slice(1, left_fluctuation.shape[axis])
                cell_fluctuation = (
                    right_fluctuation[tuple(lower_index)]
                    + left_fluctuation[tuple(upper_index)]
                )
            tangential_measure = self.precision.reduction(
                self.discretization.face_measures[axis]
            )
            if self.discretization.grid.structured_axes[axis].periodic:
                cell_measure = tangential_measure
            else:
                take = [slice(None)] * tangential_measure.ndim
                take[axis] = slice(0, tangential_measure.shape[axis] - 1)
                cell_measure = tangential_measure[tuple(take)]
            residual = self.precision.reduction(
                residual
                - cell_fluctuation
                * cell_measure[..., None]
                / self.effective_volumes[..., None]
            )
        return self.precision.storage(residual), tuple(speeds)

    def _source_value(
        self,
        time: Array,
        state: Array,
        args: Any,
        /,
    ) -> Array:
        if self.source is None:
            return jnp.zeros_like(state)
        source = self.precision.flux(
            self.source(
                self.precision.decision(time),
                self.precision.flux(state),
                self.precision.flux(self.discretization.cell_centers),
                args,
            )
        )
        if source.shape != state.shape:
            raise ValueError("Finite-volume source must match the state shape.")
        return self.precision.storage(source)

    def axis_residual(
        self,
        time: Array,
        state: Array,
        axis: int,
        args: Any = None,
        /,
    ) -> Array:
        """Return one directional conservative contribution without source terms."""
        axis_ = int(axis)
        if not 0 <= axis_ < len(self.discretization.cell_shape):
            raise ValueError("Finite-volume residual axis is out of range.")
        if not isinstance(self.method.interface_solver, AbstractNumericalFluxPlan):
            raise TypeError("Directional splitting currently requires numerical fluxes.")
        fluxes, _ = self.face_fluxes(time, state, args)
        integrated = self.precision.reduction(fluxes[axis_]) * (
            self.precision.reduction(self.discretization.face_measures[axis_][..., None])
        )
        if self.discretization.grid.structured_axes[axis_].periodic:
            difference = jnp.roll(integrated, -1, axis=axis_) - integrated
        else:
            lower = [slice(None)] * integrated.ndim
            upper = [slice(None)] * integrated.ndim
            lower[axis_] = slice(0, integrated.shape[axis_] - 1)
            upper[axis_] = slice(1, integrated.shape[axis_])
            difference = integrated[tuple(upper)] - integrated[tuple(lower)]
        return self.precision.storage(
            -self.precision.reduction(difference) / self.effective_volumes[..., None]
        )

    def __call__(self, time: Array, state: Array, args: Any = None) -> Array:
        value = jnp.asarray(state)
        if value.shape != self.discretization.state_shape:
            raise ValueError(
                f"Finite-volume state must have shape {self.discretization.state_shape}."
            )
        self.precision.validate_state(value)
        if isinstance(self.method.interface_solver, AbstractNumericalFluxPlan):
            fluxes, _ = self.face_fluxes(time, value, args)
            residual = self._flux_residual(fluxes)
        elif isinstance(self.method.interface_solver, ShallowWaterHydrostaticHLLPlan):
            contributions = self.balanced_face_contributions(time, value, args)
            residual = self._balanced_residual(contributions)
        else:
            residual, _ = self._wave_residual(time, value, args)
        residual = self.precision.reduction(residual) + self.precision.reduction(
            self._source_value(time, value, args)
        )
        if self.method.viscous is not None:
            residual = residual + self.precision.reduction(
                self.method.viscous.residual(
                    self.system,
                    time,
                    self.precision.flux(value),
                    self.discretization,
                    self.halo,
                    args,
                )
            )
        return self.precision.storage(residual)

    def _rate_from_speeds(self, speeds: tuple[Array, ...], /) -> Array:
        rate = jnp.zeros(
            self.discretization.cell_shape,
            dtype=jnp.dtype(self.precision.reduction_dtype),
        )
        for axis, face_speed in enumerate(speeds):
            weighted = self.precision.reduction(face_speed) * self.precision.reduction(
                self.discretization.face_measures[axis]
            )
            if self.discretization.grid.structured_axes[axis].periodic:
                contribution = weighted + jnp.roll(weighted, -1, axis=axis)
            else:
                lower_index = [slice(None)] * weighted.ndim
                upper_index = [slice(None)] * weighted.ndim
                lower_index[axis] = slice(0, weighted.shape[axis] - 1)
                upper_index[axis] = slice(1, weighted.shape[axis])
                contribution = weighted[tuple(lower_index)] + weighted[tuple(upper_index)]
            rate = self.precision.reduction(rate + contribution / self.effective_volumes)
        return self.precision.decision(rate)

    def stable_step(
        self,
        state: Array,
        args: Any = None,
        /,
        *,
        cfl: float = 0.45,
    ) -> Array:
        cfl_ = float(cfl)
        if not np.isfinite(cfl_) or cfl_ <= 0.0:
            raise ValueError("cfl must be finite and positive.")
        value = jnp.asarray(state)
        self.precision.validate_state(value)
        if isinstance(self.method.interface_solver, AbstractNumericalFluxPlan):
            _, speeds = self.face_fluxes(jnp.asarray(0.0), value, args)
        elif isinstance(self.method.interface_solver, ShallowWaterHydrostaticHLLPlan):
            contributions = self.balanced_face_contributions(
                jnp.asarray(0.0), value, args
            )
            speeds = tuple(
                self.precision.decision(contribution.max_speed)
                for contribution in contributions
            )
        else:
            _, speeds = self._wave_residual(jnp.asarray(0.0), value, args)
        maximum = self.precision.decision(jnp.max(self._rate_from_speeds(speeds)))
        hyperbolic_step = jnp.where(
            maximum > 0.0,
            self.precision.decision(cfl_) / maximum,
            jnp.inf,
        )
        from ...equations._shallow_water_sources import (
            ShallowWaterCoriolisSource,
        )

        if isinstance(self.source, ShallowWaterCoriolisSource):
            source_step = self.source.stable_step(
                self.discretization.cell_centers,
                safety=min(cfl_, 1.0),
            )
            hyperbolic_step = jnp.minimum(hyperbolic_step, source_step)
        if self.method.viscous is None:
            return self.precision.decision(hyperbolic_step)
        viscous_step = self.method.viscous.stable_step(
            self.system,
            self.precision.flux(value),
            self.discretization,
            args,
            safety=cfl_,
            time=jnp.asarray(0.0),
            halo=self.halo,
        )
        return self.precision.decision(jnp.minimum(hyperbolic_step, viscous_step))

    def residual_with_diagnostics(
        self,
        time: Array,
        state: Array,
        args: Any = None,
        /,
    ) -> tuple[Array, FiniteVolumeResidualDiagnostics]:
        value = jnp.asarray(state)
        self.precision.validate_state(value)
        boundary_chunks: tuple[Array, ...] = ()
        source = self._source_value(time, value, args)
        diffusive_source = jnp.zeros_like(value)
        bed_source = jnp.zeros_like(value)
        inviscid_fluxes: tuple[Array, ...] = ()
        diffusive_fluxes: tuple[Array, ...] = ()
        if isinstance(self.method.interface_solver, AbstractNumericalFluxPlan):
            inviscid_fluxes, speeds = self.face_fluxes(time, value, args)
            convective_residual = self.precision.reduction(
                self._flux_residual(inviscid_fluxes)
            )
            residual = convective_residual + self.precision.reduction(source)
            if self.method.viscous is not None:
                diffusion = self.method.viscous.evaluate(
                    self.system,
                    time,
                    self.precision.flux(value),
                    self.discretization,
                    self.halo,
                    args,
                )
                diffusive_fluxes = diffusion.face_fluxes
                diffusive_source = self.precision.storage(diffusion.cell_source)
                residual = residual + self.precision.reduction(
                    self.method.viscous.residual_from_evaluation(
                        diffusion, self.discretization
                    )
                )
            else:
                diffusive_fluxes = tuple(jnp.zeros_like(flux) for flux in inviscid_fluxes)
            fluxes = tuple(
                inviscid - diffusive
                for inviscid, diffusive in zip(
                    inviscid_fluxes, diffusive_fluxes, strict=True
                )
            )
            boundary_chunks_list: list[Array] = []
            for axis, flux in enumerate(fluxes):
                if self.discretization.grid.structured_axes[axis].periodic:
                    continue
                lower = self.precision.reduction(jnp.take(flux, 0, axis=axis))
                upper = self.precision.reduction(
                    jnp.take(flux, flux.shape[axis] - 1, axis=axis)
                )
                lower_measure = self.precision.reduction(
                    jnp.take(self.discretization.face_measures[axis], 0, axis=axis)
                )
                upper_measure = self.precision.reduction(
                    jnp.take(
                        self.discretization.face_measures[axis],
                        self.discretization.face_measures[axis].shape[axis] - 1,
                        axis=axis,
                    )
                )
                boundary_chunks_list.append(
                    upper * upper_measure[..., None] - lower * lower_measure[..., None]
                )
            boundary_chunks = tuple(boundary_chunks_list)
            boundary_flux = (
                compensated_sum_chunks(boundary_chunks, output_ndim=1)
                if boundary_chunks
                else jnp.zeros(
                    (self.discretization.component_count,),
                    dtype=jnp.dtype(self.precision.reduction_dtype),
                )
            )
        elif isinstance(self.method.interface_solver, ShallowWaterHydrostaticHLLPlan):
            contributions = self.balanced_face_contributions(time, value, args)
            inviscid_fluxes = tuple(
                self.precision.flux(contribution.normal_flux)
                for contribution in contributions
            )
            diffusive_fluxes = tuple(jnp.zeros_like(flux) for flux in inviscid_fluxes)
            fluxes = inviscid_fluxes
            speeds = tuple(
                self.precision.decision(contribution.max_speed)
                for contribution in contributions
            )
            convective_residual = self.precision.reduction(self._flux_residual(fluxes))
            bed_source = self.precision.reduction(
                self._balanced_bed_source(contributions)
            )
            residual = convective_residual + bed_source + self.precision.reduction(source)
            boundary_chunks_list = []
            for axis, contribution in enumerate(contributions):
                if self.discretization.grid.structured_axes[axis].periodic:
                    continue
                lower = self.precision.reduction(
                    jnp.take(contribution.normal_flux, 0, axis=axis)
                )
                upper = self.precision.reduction(
                    jnp.take(
                        contribution.normal_flux,
                        contribution.normal_flux.shape[axis] - 1,
                        axis=axis,
                    )
                )
                lower_measure = self.precision.reduction(
                    jnp.take(
                        self.discretization.face_measures[axis],
                        0,
                        axis=axis,
                    )
                )
                upper_measure = self.precision.reduction(
                    jnp.take(
                        self.discretization.face_measures[axis],
                        self.discretization.face_measures[axis].shape[axis] - 1,
                        axis=axis,
                    )
                )
                boundary_chunks_list.append(
                    upper * upper_measure[..., None] - lower * lower_measure[..., None]
                )
            boundary_chunks = tuple(boundary_chunks_list)
            boundary_flux = (
                compensated_sum_chunks(boundary_chunks, output_ndim=1)
                if boundary_chunks
                else jnp.zeros(
                    (self.discretization.component_count,),
                    dtype=jnp.dtype(self.precision.reduction_dtype),
                )
            )
        else:
            residual, speeds = self._wave_residual(time, value, args)
            residual = self.precision.reduction(residual) + self.precision.reduction(
                source
            )
            convective_residual = None
            fluxes = ()
            inviscid_fluxes = ()
            diffusive_fluxes = ()
            boundary_flux = jnp.full(
                (self.discretization.component_count,),
                jnp.nan,
                dtype=jnp.dtype(self.precision.reduction_dtype),
            )
        source_integral, diffusive_source_integral, bed_source_integral, defect = (
            _cartesian_residual_balance(
                self,
                source,
                diffusive_source,
                bed_source,
                residual,
                boundary_chunks,
                boundary_flux,
            )
        )
        rate = self._rate_from_speeds(speeds)
        entropy = None
        if self.entropy_pair is not None:
            if convective_residual is None:
                raise RuntimeError(
                    "Entropy pair diagnostics require a numerical flux residual."
                )
            entropy = _evaluate_finite_volume_entropy_diagnostics(
                self.entropy_pair,
                value,
                self.effective_volumes,
                convective_residual,
                source,
                precision=self.precision,
            )
        diagnostics = FiniteVolumeResidualDiagnostics(
            normal_fluxes=fluxes,
            inviscid_normal_fluxes=inviscid_fluxes,
            diffusive_normal_fluxes=diffusive_fluxes,
            signal_speeds=speeds,
            boundary_outward_flux=boundary_flux,
            bed_source_integral=bed_source_integral,
            source_integral=source_integral,
            diffusive_source_integral=diffusive_source_integral,
            conservation_defect=defect,
            maximum_rate=self.precision.decision(jnp.max(rate)),
            precision_evidence=self.precision.evidence(),
            entropy=entropy,
        )
        return self.precision.storage(residual), diagnostics

    def linearize(
        self,
        time: Array,
        state: Array,
        args: Any = None,
        /,
    ) -> tuple[
        PyTree[Array],
        Callable[[PyTree[Any]], PyTree[Array]],
        Callable[[PyTree[Any]], tuple[PyTree[Array]]],
    ]:
        linearization = la.prepare_linearization(
            lambda value: self(time, value, args), state
        )
        return (
            linearization.primal,
            linearization.pushforward,
            lambda cotangent: (linearization.pullback(cotangent),),
        )


__all__ = [
    "ConvexStateLimiterPlan",
    "FiniteVolumeMethodPlan",
    "FiniteVolumeResidualDiagnostics",
    "PreparedFiniteVolumeDynamics",
    "evaluate_cartesian_numerical_flux",
    "reconstruct_cartesian_ghosted_axis",
]
