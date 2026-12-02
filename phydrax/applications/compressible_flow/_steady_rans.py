#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Steady-state compressible FV / RANS pseudo-transient and discrete-adjoint drivers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from math import prod
from typing import Any, assert_never, final, Literal, NamedTuple, TypeAlias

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
from ...discretization.finite_volume import (
    AbstractNumericalFluxPlan,
    FiniteVolumeDiscretization,
    FiniteVolumeMethodPlan,
    MappedFiniteVolumeDiscretization,
    PiecewiseConstantReconstruction,
    PreparedFiniteVolumeDynamics,
    ViscousFluxPlan,
)
from ...equations._gas_dynamics import (
    HomogeneousMixtureCompressibleNavierStokesSystem,
    HomogeneousMixtureEulerSystem,
)
from ...equations._hyperbolic_systems import (
    AbstractAdmissibleSystem,
    AbstractConservationSystem,
    AbstractEntropyDiffusionSystem,
    CompressibleNavierStokesSystem,
    EulerSystem,
)
from ...equations._spalart_allmaras import SpalartAllmarasCompressibleSystem
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DiagonalLinearOperator,
    FailurePolicy,
    FunctionLinearOperator,
    GMRES,
    LinearizationPolicy,
    LinearSolvePolicy,
    LinearSystem,
    LineProbingStencil,
    PreconditioningPolicy,
    prepare as prepare_linear,
    prepare_linearization,
    PreparedLinearSolve,
    ProbedBlockTridiagonalPreconditionerBuilder,
    TolerancePolicy,
    TridiagonalLineMethod,
)
from ...nonlinear import (
    implicit_root_output,
    NonlinearResult,
    NonlinearSystemProblem,
    NonlinearTermination,
    ObservableSettledPolicy,
    PseudoTransient,
    root as solve_nonlinear,
)
from ...typing import parse


SteadyLinearizationMode: TypeAlias = Literal["exact", "defect-correction"]
AdjointPreconditionerSource: TypeAlias = Literal["lhs-first-order", "exact-residual"]


def _require_real_scalar(value: float, name: str, /) -> float:
    if (
        isinstance(value, bool)
        or isinstance(value, (complex, np.complexfloating))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _require_positive_int(value: int, name: str, minimum: int = 1, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _single_species_density(state: Array, /) -> Array:
    return state[..., 0]


class _CompressibleSystemLayout(NamedTuple):
    density_fn: Callable[[Array], Array]
    pressure_fn: Callable[[Array], Array]
    species_slice: slice
    momentum_slice: slice
    energy_index: int
    turbulence_index: int | None


def _compressible_system_layout(
    system: AbstractConservationSystem, /
) -> _CompressibleSystemLayout:
    if isinstance(system, SpalartAllmarasCompressibleSystem):
        return _CompressibleSystemLayout(
            density_fn=system.density,
            pressure_fn=system.pressure,
            species_slice=slice(0, system.species_count),
            momentum_slice=system.momentum_slice,
            energy_index=system.energy_index,
            turbulence_index=system.turbulence_index,
        )
    if isinstance(
        system,
        (
            HomogeneousMixtureEulerSystem,
            HomogeneousMixtureCompressibleNavierStokesSystem,
        ),
    ):
        return _CompressibleSystemLayout(
            density_fn=system.density,
            pressure_fn=system.pressure,
            species_slice=slice(0, system.species_count),
            momentum_slice=system.momentum_slice,
            energy_index=system.energy_index,
            turbulence_index=None,
        )
    if isinstance(system, (EulerSystem, CompressibleNavierStokesSystem)):
        return _CompressibleSystemLayout(
            density_fn=_single_species_density,
            pressure_fn=system.pressure,
            species_slice=slice(0, 1),
            momentum_slice=system.momentum_slice,
            energy_index=system.energy_index,
            turbulence_index=None,
        )
    raise TypeError(
        f"Unsupported compressible system {type(system).__name__!r}; "
        "provide an explicit EquationScalingPlan or a supported compressible system."
    )


def _validate_group_slices(
    group_slices: Sequence[slice] | None,
    component_count: int,
    /,
) -> tuple[slice, ...] | None:
    if group_slices is None:
        return None
    if isinstance(group_slices, (str, bytes)) or not isinstance(group_slices, Sequence):
        raise TypeError("group_slices must be a sequence of slices or None.")
    slices = tuple(group_slices)
    if not slices:
        raise ValueError("group_slices must be non-empty when provided.")
    covered: list[int] = []
    for item in slices:
        if not isinstance(item, slice):
            raise TypeError("Every entry of group_slices must be a slice.")
        start, stop, step = item.indices(component_count)
        if step != 1 or stop <= start:
            raise ValueError(
                "Each group_slices entry must be a non-empty contiguous unit-stride slice."
            )
        covered.extend(range(start, stop))
    if sorted(covered) != list(range(component_count)):
        raise ValueError(
            "group_slices must partition all conserved components without gaps or overlap."
        )
    return slices


@final
class EquationScalingPlan(StrictModule, NonTrainableState):
    """Positive diagonal state and residual nondimensionalization."""

    scales: Array
    plan_id: str = eqx.field(static=True)

    def __init__(self, scales: ArrayLike, /) -> None:
        host = np.asarray(scales, dtype=np.float64)
        if (
            host.ndim != 1
            or host.size == 0
            or np.any(~np.isfinite(host))
            or np.any(host <= 0.0)
        ):
            raise ValueError("EquationScalingPlan requires positive finite 1D scales.")
        array = jnp.asarray(host, dtype=jnp.float64)
        self.scales = array
        self.plan_id = canonical_fingerprint(
            {
                "kind": "compressible-equation-scaling",
                "scales": array_tree_fingerprint(array),
            }
        )

    @classmethod
    def identity(cls, component_count: int, /) -> EquationScalingPlan:
        count = _require_positive_int(component_count, "component_count", 1)
        return cls(np.ones((count,), dtype=np.float64))

    @classmethod
    def for_compressible_reference(
        cls,
        system: AbstractConservationSystem,
        reference_state: ArrayLike,
        /,
        *,
        transport_args: Any = None,
    ) -> EquationScalingPlan:
        """Build O(1) conserved-component scaling from one reference state."""
        layout = _compressible_system_layout(system)
        state = jnp.asarray(reference_state, dtype=jnp.float64)
        if state.ndim != 1 or state.shape[0] != system.component_count:
            raise ValueError(
                "reference_state must be a 1D vector matching system components."
            )
        state_host = np.asarray(state, dtype=np.float64)
        if not bool(np.all(np.isfinite(state_host))):
            raise ValueError("reference_state must be finite.")
        rho_ref = float(np.asarray(layout.density_fn(state), dtype=np.float64))
        p_ref = float(np.asarray(layout.pressure_fn(state), dtype=np.float64))
        if (
            not math.isfinite(rho_ref)
            or rho_ref <= 0.0
            or not math.isfinite(p_ref)
            or p_ref <= 0.0
        ):
            raise ValueError(
                "reference_state must have finite positive density and pressure."
            )
        velocity_ref = state_host[layout.momentum_slice] / rho_ref
        speed_ref = math.hypot(
            float(np.linalg.norm(velocity_ref)), math.sqrt(p_ref / rho_ref)
        )
        scales = np.ones((system.component_count,), dtype=np.float64)
        scales[layout.species_slice] = 1.0 / rho_ref
        scales[layout.momentum_slice] = 1.0 / (rho_ref * speed_ref)
        scales[layout.energy_index] = 1.0 / (rho_ref * speed_ref**2)
        if isinstance(system, SpalartAllmarasCompressibleSystem):
            gas = system.gas_state(state)
            mu_ref = float(
                np.asarray(
                    system.base.transport_properties(
                        gas, transport_args
                    ).dynamic_viscosity,
                    dtype=np.float64,
                )
            )
            if not math.isfinite(mu_ref) or mu_ref <= 0.0:
                raise ValueError(
                    "Reference transport dynamic viscosity must be finite and positive."
                )
            nu_ref = mu_ref / rho_ref
            scales[system.turbulence_index] = 1.0 / (rho_ref * nu_ref)
        return cls(scales)

    def scale_state(self, state: Array, /) -> Array:
        shape = (1,) * (state.ndim - 1) + (self.scales.shape[0],)
        return state * self.scales.astype(state.dtype).reshape(shape)

    def unscale_state(self, scaled_state: Array, /) -> Array:
        shape = (1,) * (scaled_state.ndim - 1) + (self.scales.shape[0],)
        return scaled_state / self.scales.astype(scaled_state.dtype).reshape(shape)

    def scale_residual(self, residual: Array, /) -> Array:
        shape = (1,) * (residual.ndim - 1) + (self.scales.shape[0],)
        return residual * self.scales.astype(residual.dtype).reshape(shape)


@final
class CompressibleUpdateRelaxationPlan(StrictModule, NonTrainableState):
    """Per-field and cell-localizable Newton step limiter for compressible RANS."""

    max_density_fraction: float = eqx.field(static=True)
    max_pressure_fraction: float = eqx.field(static=True)
    max_turbulence_fraction: float = eqx.field(static=True)
    minimum_scale: float = eqx.field(static=True)
    per_cell_turbulence: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_density_fraction: float = 0.25,
        max_pressure_fraction: float = 0.25,
        max_turbulence_fraction: float = 0.5,
        minimum_scale: float = 1.0e-4,
        per_cell_turbulence: bool = True,
    ) -> None:
        if not isinstance(per_cell_turbulence, bool):
            raise TypeError("per_cell_turbulence must be a bool.")
        rho_frac = _require_real_scalar(max_density_fraction, "max_density_fraction")
        p_frac = _require_real_scalar(max_pressure_fraction, "max_pressure_fraction")
        turb_frac = _require_real_scalar(
            max_turbulence_fraction, "max_turbulence_fraction"
        )
        min_scale = _require_real_scalar(minimum_scale, "minimum_scale")
        if (
            rho_frac <= 0.0
            or p_frac <= 0.0
            or turb_frac <= 0.0
            or min_scale <= 0.0
            or min_scale > 1.0
        ):
            raise ValueError(
                "Relaxation fractions must be finite positive; minimum_scale in (0, 1]."
            )
        self.max_density_fraction = rho_frac
        self.max_pressure_fraction = p_frac
        self.max_turbulence_fraction = turb_frac
        self.minimum_scale = min_scale
        self.per_cell_turbulence = per_cell_turbulence
        self.plan_id = canonical_fingerprint(
            {
                "kind": "compressible-update-relaxation",
                "max_density_fraction": rho_frac,
                "max_pressure_fraction": p_frac,
                "max_turbulence_fraction": turb_frac,
                "minimum_scale": min_scale,
                "per_cell_turbulence": per_cell_turbulence,
            }
        )

    def apply(
        self,
        system: AbstractConservationSystem,
        scaling: EquationScalingPlan,
        scaled_state: Array,
        scaled_direction: Array,
        /,
    ) -> Array:
        """Bound mean-flow density/pressure jumps independently from SA turbulence."""
        layout = _compressible_system_layout(system)
        state = scaling.unscale_state(scaled_state)
        delta = scaling.unscale_state(scaled_direction)
        dtype = state.dtype
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        density, delta_density = jax.jvp(layout.density_fn, (state,), (delta,))
        pressure, delta_pressure = jax.jvp(layout.pressure_fn, (state,), (delta,))
        rel_rho = jnp.max(
            jnp.where(
                delta_density == 0.0,
                jnp.zeros_like(density),
                jnp.abs(delta_density) / jnp.maximum(jnp.abs(density), tiny),
            )
        )
        rel_p = jnp.max(
            jnp.where(
                delta_pressure == 0.0,
                jnp.zeros_like(pressure),
                jnp.abs(delta_pressure) / jnp.maximum(jnp.abs(pressure), tiny),
            )
        )
        rho_cap = jnp.asarray(self.max_density_fraction, dtype=dtype)
        p_cap = jnp.asarray(self.max_pressure_fraction, dtype=dtype)
        min_scale = jnp.asarray(self.minimum_scale, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        omega_rho = rho_cap / jnp.maximum(rel_rho, rho_cap)
        omega_p = p_cap / jnp.maximum(rel_p, p_cap)
        omega_mean = jnp.clip(jnp.minimum(omega_rho, omega_p), min_scale, one)
        damped = omega_mean * scaled_direction
        if layout.turbulence_index is not None:
            turb_idx = layout.turbulence_index
            scaled_turb = scaled_state[..., turb_idx]
            scaled_delta_turb = scaled_direction[..., turb_idx]
            # Scaled (rho * nu_ref) = (rho * nu_ref) / (rho_ref * nu_ref) = rho / rho_ref
            # = density * scaling.scales[0], matching O(1) scaled freestream viscosity.
            turb_floor = jnp.maximum(
                jnp.abs(density) * scaling.scales[0].astype(dtype), tiny
            )
            turb_denom = jnp.maximum(jnp.abs(scaled_turb), turb_floor)
            rel_turb = jnp.where(
                scaled_delta_turb == 0.0,
                jnp.zeros_like(scaled_turb),
                jnp.abs(scaled_delta_turb) / turb_denom,
            )
            turb_cap = jnp.asarray(self.max_turbulence_fraction, dtype=dtype)
            rel_metric = rel_turb if self.per_cell_turbulence else jnp.max(rel_turb)
            omega_turb = jnp.clip(
                turb_cap / jnp.maximum(rel_metric, turb_cap),
                min_scale,
                one,
            )
            damped = damped.at[..., turb_idx].set(omega_turb * scaled_delta_turb)
        return damped


def _cell_local_spectral_rate(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    state: Array,
    args: Any,
    /,
    *,
    minimum_rate: float = 1.0e-12,
) -> Array:
    """Compute per-cell ``(sum_f lambda_f * A_f) / V_eff`` inverse pseudo-time rate."""
    _, speeds = dynamics.face_fluxes(time, state, args)
    disc = dynamics.discretization
    dtype = state.dtype
    volumes = dynamics.effective_volumes.astype(dtype)
    vol_floor = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    safe_volumes = jnp.maximum(volumes, vol_floor)
    total = jnp.zeros(disc.cell_shape, dtype=dtype)
    for axis, speed in enumerate(speeds):
        measure = disc.face_measures[axis].astype(dtype)
        face_rate = speed.astype(dtype) * measure
        if disc.grid.structured_axes[axis].periodic:
            cell_flux_sum = face_rate + jnp.roll(face_rate, -1, axis=axis)
        else:
            lo = [slice(None)] * face_rate.ndim
            hi = [slice(None)] * face_rate.ndim
            lo[axis] = slice(0, face_rate.shape[axis] - 1)
            hi[axis] = slice(1, face_rate.shape[axis])
            cell_flux_sum = face_rate[tuple(lo)] + face_rate[tuple(hi)]
        total = total + 0.5 * cell_flux_sum
    if dynamics.method.viscous is not None and isinstance(
        dynamics.system, AbstractEntropyDiffusionSystem
    ):
        diffusivity = dynamics.system.maximum_diffusivity(state, args).astype(dtype)
        for axis in range(len(disc.cell_shape)):
            measure = disc.face_measures[axis].astype(dtype)
            if disc.grid.structured_axes[axis].periodic:
                face_area = 0.5 * (measure + jnp.roll(measure, -1, axis=axis))
            else:
                lo = [slice(None)] * measure.ndim
                hi = [slice(None)] * measure.ndim
                lo[axis] = slice(0, measure.shape[axis] - 1)
                hi[axis] = slice(1, measure.shape[axis])
                face_area = 0.5 * (measure[tuple(lo)] + measure[tuple(hi)])
            # Explicit central diffusion spectral radius: 4 * nu_max * A_f^2 / V_eff^2.
            total = total + 4.0 * diffusivity * (face_area**2) / safe_volumes
    rate = total / safe_volumes
    return jnp.maximum(rate, jnp.asarray(minimum_rate, dtype=dtype))


@final
class FiniteVolumeLocalCFLMassFactory(StrictModule):
    """Build local-CFL diagonal pseudo-time mass operator ``M_i = rate_i * I``."""

    lhs_dynamics: PreparedFiniteVolumeDynamics
    scaling: EquationScalingPlan
    time: Array
    space: ArraySpace
    minimum_rate: float = eqx.field(static=True)

    def __init__(
        self,
        lhs_dynamics: PreparedFiniteVolumeDynamics,
        scaling: EquationScalingPlan,
        time: ArrayLike,
        space: ArraySpace,
        /,
        *,
        minimum_rate: float = 1.0e-12,
    ) -> None:
        if not isinstance(lhs_dynamics, PreparedFiniteVolumeDynamics):
            raise TypeError("lhs_dynamics must be PreparedFiniteVolumeDynamics.")
        if not isinstance(
            lhs_dynamics.method.interface_solver, AbstractNumericalFluxPlan
        ):
            raise TypeError(
                "FiniteVolumeLocalCFLMassFactory requires an AbstractNumericalFluxPlan."
            )
        if not isinstance(scaling, EquationScalingPlan):
            raise TypeError("scaling must be an EquationScalingPlan.")
        if scaling.scales.shape != (lhs_dynamics.system.component_count,):
            raise ValueError(
                "scaling length must match lhs_dynamics.system.component_count."
            )
        if not isinstance(space, ArraySpace):
            raise TypeError("space must be an ArraySpace.")
        if space.shape != lhs_dynamics.discretization.state_shape:
            raise ValueError("space.shape must match lhs_dynamics state_shape.")
        time_arr = jnp.asarray(time)
        if time_arr.ndim != 0:
            raise ValueError("time must be a scalar.")
        min_rate = _require_real_scalar(minimum_rate, "minimum_rate")
        if min_rate <= 0.0:
            raise ValueError("minimum_rate must be positive.")
        self.lhs_dynamics = lhs_dynamics
        self.scaling = scaling
        self.time = time_arr
        self.space = space
        self.minimum_rate = min_rate

    def __call__(
        self,
        scaled_state: PyTree[Array],
        scaled_residual: PyTree[Array],
        args: Any,
        /,
    ) -> AbstractLinearOperator:
        del scaled_residual
        if not isinstance(scaled_state, Array):
            raise TypeError("FiniteVolumeLocalCFLMassFactory requires an array state.")
        state = self.scaling.unscale_state(scaled_state)
        rate = _cell_local_spectral_rate(
            self.lhs_dynamics,
            self.time,
            state,
            args,
            minimum_rate=self.minimum_rate,
        )
        diagonal = jnp.broadcast_to(
            rate[..., None],
            self.lhs_dynamics.discretization.state_shape,
        )
        return DiagonalLinearOperator(diagonal.reshape((-1,)), space=self.space)


@final
class _UnscaledObservableCallback(StrictModule):
    """Unscale solver state before invoking a physical-state observable."""

    observable: Callable[[PyTree[Array], Any], ArrayLike]
    scaling: EquationScalingPlan

    def __call__(self, scaled_state: PyTree[Array], runtime_args: Any, /) -> ArrayLike:
        if not isinstance(scaled_state, Array):
            raise TypeError(
                "SteadyCompressibleFVPlan observable requires an array state."
            )
        return self.observable(self.scaling.unscale_state(scaled_state), runtime_args)


@final
class SteadyCompressibleFVResult(StrictModule):
    """Converged steady-state physical field and full nonlinear solver evidence."""

    state: Array
    scaled_state: Array
    nonlinear: NonlinearResult
    scaling: EquationScalingPlan
    successful: Array


def _derive_first_order_lhs_dynamics(
    dynamics: PreparedFiniteVolumeDynamics, /
) -> PreparedFiniteVolumeDynamics:
    """Construct paired 1st-order thin-layer LHS dynamics for preconditioning/defect correction."""
    viscous = (
        None
        if dynamics.method.viscous is None
        else ViscousFluxPlan(gradient_scheme="thin-layer")
    )
    lhs_method = FiniteVolumeMethodPlan(
        PiecewiseConstantReconstruction(),
        dynamics.method.interface_solver,
        positivity=None,
        viscous=viscous,
        closure=dynamics.method.closure,
        differentiability=dynamics.method.differentiability,
    )
    return PreparedFiniteVolumeDynamics(
        dynamics.system,
        dynamics.discretization,
        lhs_method,
        dynamics.boundaries,
        capacity=dynamics.capacity,
        bathymetry=dynamics.bathymetry,
        source=dynamics.source,
        source_id=dynamics.source_id,
        precision=dynamics.precision,
        entropy_pair=dynamics.entropy_pair,
    )


def _validate_compatible_lhs(
    dynamics: PreparedFiniteVolumeDynamics,
    lhs: PreparedFiniteVolumeDynamics,
    /,
) -> None:
    if not isinstance(lhs.method.interface_solver, AbstractNumericalFluxPlan):
        raise TypeError("lhs_dynamics requires an AbstractNumericalFluxPlan.")
    if lhs.discretization.cell_shape != dynamics.discretization.cell_shape:
        raise ValueError("lhs_dynamics must match dynamics cell_shape.")
    if lhs.system.component_count != dynamics.system.component_count:
        raise ValueError("lhs_dynamics must match dynamics component_count.")
    if lhs.discretization.grid.axis_names != dynamics.discretization.grid.axis_names:
        raise ValueError("lhs_dynamics must match dynamics grid axis_names.")
    dyn_periodic = tuple(
        axis.periodic for axis in dynamics.discretization.grid.structured_axes
    )
    lhs_periodic = tuple(
        axis.periodic for axis in lhs.discretization.grid.structured_axes
    )
    if lhs_periodic != dyn_periodic:
        raise ValueError("lhs_dynamics must match dynamics axis periodicity.")


class _SteadySolverControls(NamedTuple):
    initial_cfl: float
    minimum_cfl: float
    maximum_cfl: float
    growth_limit: float
    rejection_shrink: float
    gmres_restart: int
    gmres_max_steps: int
    gmres_relative_tolerance: float


def _validate_steady_controls(
    *,
    initial_cfl: float,
    minimum_cfl: float,
    maximum_cfl: float,
    growth_limit: float,
    rejection_shrink: float,
    gmres_restart: int,
    gmres_max_steps: int,
    gmres_relative_tolerance: float,
) -> _SteadySolverControls:
    init_cfl = _require_real_scalar(initial_cfl, "initial_cfl")
    min_cfl = _require_real_scalar(minimum_cfl, "minimum_cfl")
    max_cfl = _require_real_scalar(maximum_cfl, "maximum_cfl")
    growth = _require_real_scalar(growth_limit, "growth_limit")
    shrink = _require_real_scalar(rejection_shrink, "rejection_shrink")
    restart = _require_positive_int(gmres_restart, "gmres_restart", 1)
    max_steps = _require_positive_int(gmres_max_steps, "gmres_max_steps", 1)
    gmres_tol = _require_real_scalar(gmres_relative_tolerance, "gmres_relative_tolerance")
    if min_cfl <= 0.0 or not (min_cfl <= init_cfl <= max_cfl):
        raise ValueError(
            "CFL controls must satisfy 0 < minimum_cfl <= initial_cfl <= maximum_cfl."
        )
    if growth < 1.0:
        raise ValueError("growth_limit must be >= 1.0.")
    if not (0.0 < shrink < 1.0):
        raise ValueError("rejection_shrink must lie strictly in (0, 1).")
    if gmres_tol <= 0.0:
        raise ValueError("gmres_relative_tolerance must be positive.")
    return _SteadySolverControls(
        initial_cfl=init_cfl,
        minimum_cfl=min_cfl,
        maximum_cfl=max_cfl,
        growth_limit=growth,
        rejection_shrink=shrink,
        gmres_restart=restart,
        gmres_max_steps=max_steps,
        gmres_relative_tolerance=gmres_tol,
    )


def _serialize_group_slices(
    group_slices: tuple[slice, ...] | None, /
) -> list[list[int | None]] | None:
    if group_slices is None:
        return None
    return [[item.start, item.stop, item.step] for item in group_slices]


@final
class SteadyCompressibleFVPlan(StrictModule):
    """Exact-Jacobian or defect-correction local-CFL PTC + exact-adjoint FV RANS driver."""

    dynamics: PreparedFiniteVolumeDynamics
    lhs_dynamics: PreparedFiniteVolumeDynamics
    scaling: EquationScalingPlan
    relaxation: CompressibleUpdateRelaxationPlan
    line_axis: int = eqx.field(static=True)
    initial_cfl: float = eqx.field(static=True)
    minimum_cfl: float = eqx.field(static=True)
    maximum_cfl: float = eqx.field(static=True)
    growth_limit: float = eqx.field(static=True)
    rejection_shrink: float = eqx.field(static=True)
    gmres_restart: int = eqx.field(static=True)
    gmres_max_steps: int = eqx.field(static=True)
    gmres_relative_tolerance: float = eqx.field(static=True)
    probing_stencil: LineProbingStencil = eqx.field(static=True)
    adjoint_probing_stencil: LineProbingStencil = eqx.field(static=True)
    group_slices: tuple[slice, ...] | None = eqx.field(static=True)
    line_method: TridiagonalLineMethod = eqx.field(static=True)
    linearization_mode: SteadyLinearizationMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        /,
        *,
        lhs_dynamics: PreparedFiniteVolumeDynamics | None = None,
        line_axis: int = 1,
        scaling: EquationScalingPlan | None = None,
        relaxation: CompressibleUpdateRelaxationPlan | None = None,
        initial_cfl: float = 2.0,
        minimum_cfl: float = 1.0e-3,
        maximum_cfl: float = 1.0e8,
        growth_limit: float = 2.5,
        rejection_shrink: float = 0.5,
        gmres_restart: int = 40,
        gmres_max_steps: int = 40,
        gmres_relative_tolerance: float = 1.0e-2,
        probing_stencil: LineProbingStencil = "star-1",
        adjoint_probing_stencil: LineProbingStencil = "diamond-2",
        group_slices: Sequence[slice] | None = None,
        line_method: TridiagonalLineMethod = "cyclic-reduction",
        linearization_mode: SteadyLinearizationMode = "exact",
    ) -> None:
        if not isinstance(dynamics, PreparedFiniteVolumeDynamics):
            raise TypeError("dynamics must be PreparedFiniteVolumeDynamics.")
        if not isinstance(dynamics.method.interface_solver, AbstractNumericalFluxPlan):
            raise TypeError(
                "SteadyCompressibleFVPlan requires an AbstractNumericalFluxPlan."
            )
        lhs = (
            _derive_first_order_lhs_dynamics(dynamics)
            if lhs_dynamics is None
            else lhs_dynamics
        )
        if not isinstance(lhs, PreparedFiniteVolumeDynamics):
            raise TypeError("lhs_dynamics must be PreparedFiniteVolumeDynamics or None.")
        _validate_compatible_lhs(dynamics, lhs)
        if isinstance(line_axis, bool) or not isinstance(line_axis, int):
            raise TypeError("line_axis must be an integer.")
        ndim = len(dynamics.discretization.cell_shape)
        resolved_axis = line_axis + ndim if line_axis < 0 else line_axis
        if not 0 <= resolved_axis < ndim:
            raise ValueError("line_axis is out of bounds for the spatial grid.")
        scaling_ = (
            EquationScalingPlan.identity(dynamics.system.component_count)
            if scaling is None
            else scaling
        )
        if not isinstance(scaling_, EquationScalingPlan):
            raise TypeError("scaling must be EquationScalingPlan or None.")
        if scaling_.scales.shape != (dynamics.system.component_count,):
            raise ValueError("scaling length must match dynamics.system.component_count.")
        relaxation_ = (
            CompressibleUpdateRelaxationPlan() if relaxation is None else relaxation
        )
        if not isinstance(relaxation_, CompressibleUpdateRelaxationPlan):
            raise TypeError(
                "relaxation must be CompressibleUpdateRelaxationPlan or None."
            )
        controls = _validate_steady_controls(
            initial_cfl=initial_cfl,
            minimum_cfl=minimum_cfl,
            maximum_cfl=maximum_cfl,
            growth_limit=growth_limit,
            rejection_shrink=rejection_shrink,
            gmres_restart=gmres_restart,
            gmres_max_steps=gmres_max_steps,
            gmres_relative_tolerance=gmres_relative_tolerance,
        )
        slices_ = _validate_group_slices(group_slices, dynamics.system.component_count)
        probing_ = parse(probing_stencil, LineProbingStencil, "probing_stencil")
        adj_probing_ = parse(
            adjoint_probing_stencil, LineProbingStencil, "adjoint_probing_stencil"
        )
        method_ = parse(line_method, TridiagonalLineMethod, "line_method")
        lin_mode_ = parse(
            linearization_mode, SteadyLinearizationMode, "linearization_mode"
        )
        self.dynamics = dynamics
        self.lhs_dynamics = lhs
        self.scaling = scaling_
        self.relaxation = relaxation_
        self.line_axis = resolved_axis
        self.initial_cfl = controls.initial_cfl
        self.minimum_cfl = controls.minimum_cfl
        self.maximum_cfl = controls.maximum_cfl
        self.growth_limit = controls.growth_limit
        self.rejection_shrink = controls.rejection_shrink
        self.gmres_restart = controls.gmres_restart
        self.gmres_max_steps = controls.gmres_max_steps
        self.gmres_relative_tolerance = controls.gmres_relative_tolerance
        self.probing_stencil = probing_
        self.adjoint_probing_stencil = adj_probing_
        self.group_slices = slices_
        self.line_method = method_
        self.linearization_mode = lin_mode_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "steady-compressible-fv-plan",
                "dynamics": dynamics.dynamics_id,
                "lhs_dynamics": lhs.dynamics_id,
                "scaling": scaling_.plan_id,
                "relaxation": relaxation_.plan_id,
                "line_axis": resolved_axis,
                "initial_cfl": controls.initial_cfl,
                "minimum_cfl": controls.minimum_cfl,
                "maximum_cfl": controls.maximum_cfl,
                "growth_limit": controls.growth_limit,
                "rejection_shrink": controls.rejection_shrink,
                "gmres_restart": controls.gmres_restart,
                "gmres_max_steps": controls.gmres_max_steps,
                "gmres_relative_tolerance": controls.gmres_relative_tolerance,
                "group_slices": _serialize_group_slices(slices_),
                "probing_stencil": probing_,
                "adjoint_probing_stencil": adj_probing_,
                "line_method": method_,
                "linearization_mode": lin_mode_,
            }
        )

    def _periodic_axes(self) -> tuple[bool, ...]:
        return tuple(
            axis.periodic for axis in self.dynamics.discretization.grid.structured_axes
        )

    def _build_preconditioner_builder(
        self, stencil: LineProbingStencil, /
    ) -> ProbedBlockTridiagonalPreconditionerBuilder:
        return ProbedBlockTridiagonalPreconditionerBuilder(
            self.dynamics.discretization.cell_shape,
            self.dynamics.system.component_count,
            self.line_axis,
            stencil=stencil,
            periodic_axes=self._periodic_axes(),
            group_slices=self.group_slices,
            method=self.line_method,
        )

    def _build_primal_linear_policy(self) -> LinearSolvePolicy:
        return LinearSolvePolicy(
            GMRES(
                restart=self.gmres_restart,
                stagnation_iterations=self.gmres_max_steps,
                orthogonalization="cgs2",
            ),
            tolerance=TolerancePolicy(
                relative=self.gmres_relative_tolerance,
                absolute=0.0,
                max_steps=self.gmres_max_steps,
            ),
            preconditioning=PreconditioningPolicy(
                self._build_preconditioner_builder(self.probing_stencil), side="right"
            ),
            failure=FailurePolicy("status"),
        )

    def _wrap_observable_settled(
        self, observable_settled: ObservableSettledPolicy | None, /
    ) -> ObservableSettledPolicy | None:
        if observable_settled is None:
            return None
        if not isinstance(observable_settled, ObservableSettledPolicy):
            raise TypeError(
                "observable_settled must be an ObservableSettledPolicy or None."
            )
        return ObservableSettledPolicy(
            _UnscaledObservableCallback(observable_settled.observable, self.scaling),
            window=observable_settled.window,
            tolerance=observable_settled.tolerance,
            relative_residual_gate=observable_settled.relative_residual_gate,
            policy_id=f"unscaled:{observable_settled.policy_id}:{self.scaling.plan_id}",
        )

    def with_discretization(
        self,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        /,
    ) -> SteadyCompressibleFVPlan:
        """Return a plan with updated traced/host geometry for shape optimization."""
        return eqx.tree_at(
            lambda item: (item.dynamics, item.lhs_dynamics),
            self,
            (
                self.dynamics.with_discretization(discretization),
                self.lhs_dynamics.with_discretization(discretization),
            ),
        )

    def solve(
        self,
        initial_state: ArrayLike,
        args: Any = None,
        /,
        *,
        time: ArrayLike = 0.0,
        termination: NonlinearTermination | None = None,
        observable_settled: ObservableSettledPolicy | None = None,
        stalled_steps: int | None = 8,
    ) -> SteadyCompressibleFVResult:
        """Converge steady state ``-dynamics(time, U, args) = 0`` via local-CFL PTC."""
        state0 = jnp.asarray(initial_state)
        if state0.shape != self.dynamics.discretization.state_shape:
            raise ValueError(
                f"initial_state must have shape {self.dynamics.discretization.state_shape}."
            )
        time_arr = jnp.asarray(time, dtype=state0.dtype)
        if time_arr.ndim != 0:
            raise ValueError("time must be a scalar.")
        if termination is not None and not isinstance(termination, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination or None.")
        wrapped_observable = self._wrap_observable_settled(observable_settled)
        space = ArraySpace(self.dynamics.discretization.state_shape, dtype=state0.dtype)
        scaling = self.scaling
        dynamics = self.dynamics
        lhs_dynamics = self.lhs_dynamics
        relaxation = self.relaxation

        # Steady root F(U) = -dU/dt has positive real-part Jacobian eigenvalues,
        # matching +(1/CFL) * M in PseudoTransient.
        def scaled_residual(scaled: Array, runtime_args: Any) -> Array:
            physical = scaling.unscale_state(scaled)
            return scaling.scale_residual(-dynamics(time_arr, physical, runtime_args))

        def scaled_lhs_residual(scaled: Array, runtime_args: Any) -> Array:
            physical = scaling.unscale_state(scaled)
            return scaling.scale_residual(-lhs_dynamics(time_arr, physical, runtime_args))

        def valid(
            scaled: Array,
            residual: Array,
            auxiliary: Any,
            runtime_args: Any,
        ) -> Array:
            del residual, auxiliary, runtime_args
            physical = scaling.unscale_state(scaled)
            if isinstance(dynamics.system, AbstractAdmissibleSystem):
                return jnp.all(dynamics.system.admissible(physical))
            return jnp.asarray(True)

        def step_relax(scaled: Array, direction: Array, runtime_args: Any) -> Array:
            del runtime_args
            return relaxation.apply(dynamics.system, scaling, scaled, direction)

        def lhs_linear_setup(
            scaled: PyTree[Array], runtime_args: Any
        ) -> AbstractLinearOperator:
            if not isinstance(scaled, Array):
                raise TypeError("SteadyCompressibleFVPlan requires an array state.")
            linearized = prepare_linearization(
                lambda x: scaled_lhs_residual(x, runtime_args),
                scaled,
                policy=LinearizationPolicy("store"),
            )
            return FunctionLinearOperator(
                lambda v: linearized.jvp(v),
                source=space,
                target=space,
                operator_id=f"fv-lhs-1st-setup:{lhs_dynamics.dynamics_id}",
            )

        match self.linearization_mode:
            case "exact":
                lin_residual = None
                lin_residual_id = None
                problem_linear_setup = lhs_linear_setup
            case "defect-correction":
                lin_residual = scaled_lhs_residual
                lin_residual_id = f"fv-lhs-1st:{lhs_dynamics.dynamics_id}"
                problem_linear_setup = None
            case _:
                assert_never(self.linearization_mode)

        method = PseudoTransient(
            linear=self._build_primal_linear_policy(),
            initial_step=self.initial_cfl,
            minimum_step=self.minimum_cfl,
            maximum_step=self.maximum_cfl,
            growth_limit=self.growth_limit,
            rejection_shrink=self.rejection_shrink,
            mass_operator_factory=FiniteVolumeLocalCFLMassFactory(
                lhs_dynamics, scaling, time_arr, space
            ),
            mass_operator_id=f"fv-local-cfl:{self.plan_id}",
            linearization_residual=lin_residual,
            linearization_residual_id=lin_residual_id,
            acceptance="linear-reduction",
            linear_reduction_tolerance=0.95,
            norm_reference="peak",
            step_relaxation=step_relax,
            step_relaxation_id=relaxation.plan_id,
            stalled_steps=stalled_steps,
            observable_settled=wrapped_observable,
        )
        problem = NonlinearSystemProblem(
            scaled_residual,
            state_space=space,
            residual_space=space,
            linear_setup=problem_linear_setup,
            validity=valid,
            problem_id=f"steady-compressible-fv:{self.plan_id}",
        )
        termination_ = (
            NonlinearTermination(
                absolute_residual=1.0e-12,
                relative_residual=1.0e-10,
                maximum_steps=120,
            )
            if termination is None
            else termination
        )
        result = solve_nonlinear(
            problem,
            scaling.scale_state(state0),
            method=method,
            termination=termination_,
            args=args,
        )
        scaled_star = jnp.asarray(result.state)
        return SteadyCompressibleFVResult(
            state=scaling.unscale_state(scaled_star),
            scaled_state=scaled_star,
            nonlinear=result,
            scaling=scaling,
            successful=result.successful,
        )

    def _build_adjoint_linear_preparer(
        self,
        converged: SteadyCompressibleFVResult,
        source_mode: AdjointPreconditionerSource,
        time_: Array,
        args: Any,
        root_space: ArraySpace,
        *,
        restart: int,
        max_steps: int,
        relative_tolerance: float,
        absolute_tolerance: float,
    ) -> Callable[[AbstractLinearOperator], PreparedLinearSolve]:
        match source_mode:
            case "lhs-first-order":
                stencil = self.probing_stencil
            case "exact-residual":
                stencil = self.adjoint_probing_stencil
            case _:
                assert_never(source_mode)
        builder = self._build_preconditioner_builder(stencil)
        state_shape = self.dynamics.discretization.state_shape
        flat_size = prod(state_shape)
        scaling = converged.scaling
        lhs_dynamics = self.lhs_dynamics

        def prepare_linear_solve(
            flat_operator: AbstractLinearOperator,
        ) -> PreparedLinearSolve:
            setup_operator: AbstractLinearOperator | None
            match source_mode:
                case "lhs-first-order":
                    stopped_root = jax.lax.stop_gradient(
                        converged.scaled_state.reshape((flat_size,))
                    )

                    def flat_lhs(flat_scaled: Array) -> Array:
                        physical = scaling.unscale_state(flat_scaled.reshape(state_shape))
                        return scaling.scale_residual(
                            -lhs_dynamics(time_, physical, args)
                        ).reshape((flat_size,))

                    lhs_lin = prepare_linearization(
                        flat_lhs, stopped_root, policy=LinearizationPolicy("store")
                    )
                    setup_operator = FunctionLinearOperator(
                        lambda v: lhs_lin.jvp(v),
                        source=root_space,
                        target=root_space,
                        transpose_action=lambda w: lhs_lin.vjp(w),
                        operator_id=f"fv-adjoint-lhs-setup:{lhs_dynamics.dynamics_id}",
                    )
                case "exact-residual":
                    setup_operator = None
                case _:
                    assert_never(source_mode)
            policy = LinearSolvePolicy(
                GMRES(
                    restart=restart,
                    stagnation_iterations=max_steps,
                    orthogonalization="cgs2",
                ),
                tolerance=TolerancePolicy(
                    relative=relative_tolerance,
                    absolute=absolute_tolerance,
                    max_steps=max_steps,
                ),
                preconditioning=PreconditioningPolicy(
                    builder, setup_operator=setup_operator, side="right"
                ),
                failure=FailurePolicy("status"),
            )
            return prepare_linear(LinearSystem(flat_operator), policy)

        return prepare_linear_solve

    def attach_implicit_observables(
        self,
        converged: SteadyCompressibleFVResult,
        parameters: Any,
        receipt: Any,
        /,
        *,
        residual_and_output: Callable[[Array, Any], tuple[Array, Any]],
        args: Any = None,
        time: ArrayLike = 0.0,
        adjoint_preconditioner: AdjointPreconditionerSource = "lhs-first-order",
        adjoint_restart: int = 80,
        adjoint_max_steps: int = 400,
        adjoint_tolerance: float = 1.0e-10,
        adjoint_absolute_tolerance: float = 0.0,
    ) -> tuple[Array, Any]:
        """Attach exact discrete tangent and adjoint derivatives to converged observables.

        ``residual_and_output(physical_state, parameters)`` must return
        ``(dynamics_rate, observable)`` where steady state satisfies
        ``dynamics_rate == 0``. The exact 2nd-order Jacobian is preconditioned by
        stencil-colored LDU block cyclic reduction (defaulting to the 1st-order
        thin-layer LHS setup with ``star-1`` coloring, or ``exact-residual`` with
        ``adjoint_probing_stencil``), whose transpose is exact with zero
        re-factorization.
        """
        if not isinstance(converged, SteadyCompressibleFVResult):
            raise TypeError("converged must be a SteadyCompressibleFVResult.")
        if not callable(residual_and_output):
            raise TypeError("residual_and_output must be callable.")
        state_shape = self.dynamics.discretization.state_shape
        if converged.scaled_state.shape != state_shape:
            raise ValueError(f"converged.scaled_state must have shape {state_shape}.")
        if converged.scaling.scales.shape != (self.dynamics.system.component_count,):
            raise ValueError(
                "converged.scaling length must match dynamics.system.component_count."
            )
        source_mode = parse(
            adjoint_preconditioner,
            AdjointPreconditionerSource,
            "adjoint_preconditioner",
        )
        restart = _require_positive_int(adjoint_restart, "adjoint_restart", 1)
        max_steps = _require_positive_int(adjoint_max_steps, "adjoint_max_steps", 1)
        tol_rel = _require_real_scalar(adjoint_tolerance, "adjoint_tolerance")
        tol_abs = _require_real_scalar(
            adjoint_absolute_tolerance, "adjoint_absolute_tolerance"
        )
        if tol_rel <= 0.0:
            raise ValueError("adjoint_tolerance must be positive.")
        if tol_abs < 0.0:
            raise ValueError("adjoint_absolute_tolerance must be nonnegative.")
        flat_size = prod(state_shape)
        dtype = converged.scaled_state.dtype
        time_ = jnp.asarray(time, dtype=dtype)
        if time_.ndim != 0:
            raise ValueError("time must be a scalar.")
        root_space = ArraySpace((flat_size,), dtype=dtype)
        scaling = converged.scaling

        def flat_residual_and_output(
            flat_scaled: Array, params: Any
        ) -> tuple[Array, Any]:
            physical = scaling.unscale_state(flat_scaled.reshape(state_shape))
            rate, output = residual_and_output(physical, params)
            return scaling.scale_residual(-rate).reshape((flat_size,)), output

        prepare_linear_solve = self._build_adjoint_linear_preparer(
            converged,
            source_mode,
            time_,
            args,
            root_space,
            restart=restart,
            max_steps=max_steps,
            relative_tolerance=tol_rel,
            absolute_tolerance=tol_abs,
        )
        flat_star, output = implicit_root_output(
            converged.scaled_state.reshape((flat_size,)),
            parameters,
            receipt,
            converged.successful,
            residual_and_output=flat_residual_and_output,
            root_space=root_space,
            prepare_linear_solve=prepare_linear_solve,
        )
        return scaling.unscale_state(flat_star.reshape(state_shape)), output


__all__ = [
    "AdjointPreconditionerSource",
    "CompressibleUpdateRelaxationPlan",
    "EquationScalingPlan",
    "FiniteVolumeLocalCFLMassFactory",
    "SteadyCompressibleFVPlan",
    "SteadyCompressibleFVResult",
    "SteadyLinearizationMode",
]
