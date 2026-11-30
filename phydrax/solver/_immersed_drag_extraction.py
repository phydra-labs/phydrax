#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Confined-pipe and control-shell hydrodynamic load extractors.

Both extractors operate on pure-JAX arrays with zero host synchronization and
explicit ``jax.lax.Precision.HIGHEST`` contractions, making them directly
reusable across LBM, Bouzidi-wall, and MAC immersed-boundary solvers as well as
differentiable design workflows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import assert_never, final, Literal

import jax
import jax.numpy as jnp
from jax import Array

import phydrax.ein as ein

from .._admissibility import safe_norm
from .._dtype_names import inexact_result_type
from .._strict import StrictModule
from ..typing import Bool, ConvertibleToArray, Dim, Float, parse, Scalar, Scope


type FlowAxis = Literal[0, 1, 2]

_HIGHEST = jax.lax.Precision.HIGHEST


def _contract(subscripts: str, /, *operands: Array) -> Array:
    """Execute one contraction via ``phydrax.ein.contract`` at HIGHEST precision."""
    return ein.contract(
        subscripts,
        *operands,
        use_blas=False,
        precision=_HIGHEST,
    )


class _ShellPointDim(Dim, minimum=1):
    """Quadrature points on one oriented closed control shell."""


class _InletPointDim(Dim, minimum=1):
    """Quadrature points on the inlet pipe or channel cross-section."""


class _OutletPointDim(Dim, minimum=1):
    """Quadrature points on the outlet pipe or channel cross-section."""


@final
class ImmersedDragExtractionResult(StrictModule):
    """Hydrodynamic force and torque decomposition with finite/validity flags.

    Forces represent the hydrodynamic load exerted by the fluid on the enclosed
    immersed body (positive in the direction the fluid pushes the body).
    """

    __strict_contract__ = True

    force: Float[Literal[3]]
    torque: Float[Literal[3]]
    pressure_contribution: Float[Literal[3]]
    viscous_contribution: Float[Literal[3]]
    momentum_flux_contribution: Float[Literal[3]]
    wall_shear_contribution: Float[Literal[3]]
    ledger_comparison_residual: Float[Scalar] | None
    finite: Bool[Scalar]
    valid: Bool[Scalar]


def _check_real_numeric(value: ConvertibleToArray, name: str, /) -> Array:
    if isinstance(value, (bool, str, bytes, Mapping)):
        raise TypeError(f"{name} must be a real numeric array-like value.")
    array = value if isinstance(value, Array) else jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.bool_) or jnp.issubdtype(
        array.dtype, jnp.complexfloating
    ):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype}.")
    if not (
        jnp.issubdtype(array.dtype, jnp.floating)
        or jnp.issubdtype(array.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype}.")
    return array


def _promoted_real_dtype(
    *named_values: tuple[str, ConvertibleToArray | None],
) -> jnp.dtype:
    dtypes = [
        _check_real_numeric(val, name).dtype
        for name, val in named_values
        if val is not None
    ]
    return inexact_result_type(jnp.result_type(*dtypes))


def _as_real_array(value: ConvertibleToArray, dtype: jnp.dtype, name: str, /) -> Array:
    array = _check_real_numeric(value, name)
    return array if array.dtype == dtype else array.astype(dtype)


def _parse_flow_axis(flow_axis: FlowAxis, /) -> FlowAxis:
    if isinstance(flow_axis, bool) or not isinstance(flow_axis, int):
        raise TypeError(
            f"flow_axis must be an exact integer in (0, 1, 2); got {flow_axis!r}."
        )
    return parse(flow_axis, FlowAxis, "flow_axis")


def _axis_unit_vector(axis: FlowAxis, dtype: jnp.dtype, /) -> Array:
    match axis:
        case 0:
            return jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
        case 1:
            return jnp.asarray((0.0, 1.0, 0.0), dtype=dtype)
        case 2:
            return jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)
        case unreachable:
            assert_never(unreachable)


def _axial_component(
    value: ConvertibleToArray,
    axis_unit: Array,
    dtype: jnp.dtype,
    name: str,
    /,
) -> tuple[Array, Array]:
    array = _as_real_array(value, dtype, name)
    raw_finite = jnp.all(jnp.isfinite(array))
    if array.shape == ():
        return array, raw_finite
    if array.shape == (3,):
        return _contract("i,i->", array, axis_unit), raw_finite
    raise ValueError(
        f"{name} must be a scalar or length-3 vector; got shape {array.shape}."
    )


def _inlet_axial_velocity(
    value: ConvertibleToArray,
    axis_unit: Array,
    dtype: jnp.dtype,
    scope: Scope,
    /,
) -> tuple[Array, Array]:
    array = _as_real_array(value, dtype, "inlet_velocity")
    raw_finite = jnp.all(jnp.isfinite(array))
    if array.ndim == 2:
        vectors = parse(
            array,
            Float[_InletPointDim, Literal[3]],
            "inlet_velocity",
            scope=scope,
        )
        return _contract("ni,i->n", vectors, axis_unit), raw_finite
    if array.ndim == 1:
        axial = parse(array, Float[_InletPointDim], "inlet_velocity", scope=scope)
        return axial, raw_finite
    raise ValueError(
        f"inlet_velocity must have shape (N,) or (N, 3); got shape {array.shape}."
    )


def _outlet_axial_velocity(
    value: ConvertibleToArray,
    axis_unit: Array,
    dtype: jnp.dtype,
    scope: Scope,
    /,
) -> tuple[Array, Array]:
    array = _as_real_array(value, dtype, "outlet_velocity")
    raw_finite = jnp.all(jnp.isfinite(array))
    if array.ndim == 2:
        vectors = parse(
            array,
            Float[_OutletPointDim, Literal[3]],
            "outlet_velocity",
            scope=scope,
        )
        return _contract("ni,i->n", vectors, axis_unit), raw_finite
    if array.ndim == 1:
        axial = parse(array, Float[_OutletPointDim], "outlet_velocity", scope=scope)
        return axial, raw_finite
    raise ValueError(
        f"outlet_velocity must have shape (N,) or (N, 3); got shape {array.shape}."
    )


def _shell_density(
    density: ConvertibleToArray | None,
    dtype: jnp.dtype,
    scope: Scope,
    /,
) -> Array | None:
    if density is None:
        return None
    array = _as_real_array(density, dtype, "density")
    if array.ndim == 0:
        return parse(array, Float[Scalar], "density", scope=scope)
    if array.ndim == 1:
        return parse(array, Float[_ShellPointDim], "density", scope=scope)
    raise ValueError(
        f"density must be a scalar or have shell-point shape (N,); got {array.shape}."
    )


def _parse_shell_inputs(
    velocity_on_shell: ConvertibleToArray,
    velocity_gradient_on_shell: ConvertibleToArray,
    pressure_on_shell: ConvertibleToArray,
    shell_points: ConvertibleToArray,
    shell_normals: ConvertibleToArray,
    shell_weights: ConvertibleToArray,
    dynamic_viscosity: ConvertibleToArray,
    reference_center: ConvertibleToArray,
    reference_ledger_force: ConvertibleToArray | None,
    density: ConvertibleToArray | None,
    /,
) -> tuple[
    jnp.dtype,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array | None,
    Array | None,
]:
    dtype = _promoted_real_dtype(
        ("velocity_on_shell", velocity_on_shell),
        ("velocity_gradient_on_shell", velocity_gradient_on_shell),
        ("pressure_on_shell", pressure_on_shell),
        ("shell_points", shell_points),
        ("shell_normals", shell_normals),
        ("shell_weights", shell_weights),
        ("dynamic_viscosity", dynamic_viscosity),
        ("reference_center", reference_center),
        ("reference_ledger_force", reference_ledger_force),
        ("density", density),
    )
    scope = Scope()
    velocity = parse(
        _as_real_array(velocity_on_shell, dtype, "velocity_on_shell"),
        Float[_ShellPointDim, Literal[3]],
        "velocity_on_shell",
        scope=scope,
    )
    velocity_gradient = parse(
        _as_real_array(velocity_gradient_on_shell, dtype, "velocity_gradient_on_shell"),
        Float[_ShellPointDim, Literal[3], Literal[3]],
        "velocity_gradient_on_shell",
        scope=scope,
    )
    pressure = parse(
        _as_real_array(pressure_on_shell, dtype, "pressure_on_shell"),
        Float[_ShellPointDim],
        "pressure_on_shell",
        scope=scope,
    )
    points = parse(
        _as_real_array(shell_points, dtype, "shell_points"),
        Float[_ShellPointDim, Literal[3]],
        "shell_points",
        scope=scope,
    )
    normals = parse(
        _as_real_array(shell_normals, dtype, "shell_normals"),
        Float[_ShellPointDim, Literal[3]],
        "shell_normals",
        scope=scope,
    )
    weights = parse(
        _as_real_array(shell_weights, dtype, "shell_weights"),
        Float[_ShellPointDim],
        "shell_weights",
        scope=scope,
    )
    mu = parse(
        _as_real_array(dynamic_viscosity, dtype, "dynamic_viscosity"),
        Float[Scalar],
        "dynamic_viscosity",
        scope=scope,
    )
    center = parse(
        _as_real_array(reference_center, dtype, "reference_center"),
        Float[Literal[3]],
        "reference_center",
        scope=scope,
    )
    ledger_force = (
        None
        if reference_ledger_force is None
        else parse(
            _as_real_array(reference_ledger_force, dtype, "reference_ledger_force"),
            Float[Literal[3]],
            "reference_ledger_force",
            scope=scope,
        )
    )
    rho = _shell_density(density, dtype, scope)
    return (
        dtype,
        velocity,
        velocity_gradient,
        pressure,
        points,
        normals,
        weights,
        mu,
        center,
        ledger_force,
        rho,
    )


def extract_shell_cauchy_wrench(
    velocity_on_shell: ConvertibleToArray,
    velocity_gradient_on_shell: ConvertibleToArray,
    pressure_on_shell: ConvertibleToArray,
    shell_points: ConvertibleToArray,
    shell_normals: ConvertibleToArray,
    shell_weights: ConvertibleToArray,
    dynamic_viscosity: ConvertibleToArray,
    reference_center: ConvertibleToArray,
    /,
    *,
    reference_ledger_force: ConvertibleToArray | None = None,
    density: ConvertibleToArray | None = None,
) -> ImmersedDragExtractionResult:
    """Integrate Cauchy stress (and optional convective flux) on a closed shell.

    For an enclosing control shell lying in the fluid outside the diffuse IB
    forcing band with outward unit normals ``shell_normals`` (pointing away from
    the enclosed body), integrates:

        sigma = -p I + mu (grad u + grad u^T)
        F = integral_shell (sigma . n) dS [- integral_shell rho u (u . n) dS]
        tau = integral_shell (x - c) x (sigma . n [- rho u (u . n)]) dS

    giving the hydrodynamic force and torque exerted by the fluid on the body.
    """
    (
        dtype,
        velocity,
        velocity_gradient,
        pressure,
        points,
        normals,
        weights,
        mu,
        center,
        ledger_force,
        rho,
    ) = _parse_shell_inputs(
        velocity_on_shell,
        velocity_gradient_on_shell,
        pressure_on_shell,
        shell_points,
        shell_normals,
        shell_weights,
        dynamic_viscosity,
        reference_center,
        reference_ledger_force,
        density,
    )

    twice_strain_rate = velocity_gradient + jnp.swapaxes(velocity_gradient, -1, -2)
    pressure_traction = -pressure[:, None] * normals
    viscous_traction = mu * _contract("nij,nj->ni", twice_strain_rate, normals)
    pressure_contribution = _contract("n,ni->i", weights, pressure_traction)
    viscous_contribution = _contract("n,ni->i", weights, viscous_traction)
    if rho is None:
        momentum_flux_traction = jnp.zeros_like(pressure_traction)
        momentum_flux_contribution = jnp.zeros((3,), dtype=dtype)
        rho_finite = jnp.asarray(True, dtype=jnp.bool_)
        rho_valid = jnp.asarray(True, dtype=jnp.bool_)
    else:
        normal_velocity = _contract("ni,ni->n", velocity, normals)
        momentum_flux_traction = -(rho * normal_velocity)[:, None] * velocity
        momentum_flux_contribution = _contract("n,ni->i", weights, momentum_flux_traction)
        rho_finite = jnp.all(jnp.isfinite(rho))
        rho_valid = jnp.all(rho > jnp.asarray(0.0, dtype=dtype))

    total_traction = pressure_traction + viscous_traction + momentum_flux_traction
    force = pressure_contribution + viscous_contribution + momentum_flux_contribution
    lever_arm = points - center[None, :]
    torque_density = jnp.cross(lever_arm, total_traction)
    torque = _contract("n,ni->i", weights, torque_density)
    wall_shear_contribution = jnp.zeros((3,), dtype=dtype)

    if ledger_force is None:
        ledger_residual: Array | None = None
        ledger_finite = jnp.asarray(True, dtype=jnp.bool_)
    else:
        ledger_residual = safe_norm(force - ledger_force)
        ledger_finite = jnp.all(jnp.isfinite(ledger_force)) & jnp.isfinite(
            ledger_residual
        )

    normal_norms = safe_norm(normals, axis=-1)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    unit_tol = jnp.asarray(1.0e-5, dtype=dtype)
    finite = (
        jnp.all(jnp.isfinite(velocity))
        & jnp.all(jnp.isfinite(velocity_gradient))
        & jnp.all(jnp.isfinite(pressure))
        & jnp.all(jnp.isfinite(points))
        & jnp.all(jnp.isfinite(normals))
        & jnp.all(jnp.isfinite(weights))
        & jnp.isfinite(mu)
        & jnp.all(jnp.isfinite(center))
        & rho_finite
        & ledger_finite
        & jnp.all(jnp.isfinite(force))
        & jnp.all(jnp.isfinite(torque))
    )
    valid = (
        finite
        & (mu >= zero)
        & rho_valid
        & jnp.all(weights >= zero)
        & (jnp.sum(weights) > zero)
        & jnp.all(jnp.abs(normal_norms - one) <= unit_tol)
    )
    return ImmersedDragExtractionResult(
        force=force,
        torque=torque,
        pressure_contribution=pressure_contribution,
        viscous_contribution=viscous_contribution,
        momentum_flux_contribution=momentum_flux_contribution,
        wall_shear_contribution=wall_shear_contribution,
        ledger_comparison_residual=ledger_residual,
        finite=finite,
        valid=valid,
    )


def _parse_pipe_inputs(
    inlet_velocity: ConvertibleToArray,
    outlet_velocity: ConvertibleToArray,
    inlet_pressure: ConvertibleToArray,
    outlet_pressure: ConvertibleToArray,
    inlet_weights: ConvertibleToArray,
    outlet_weights: ConvertibleToArray,
    flow_axis: FlowAxis,
    density: ConvertibleToArray,
    wall_shear_force: ConvertibleToArray,
    body_force_integral: ConvertibleToArray | None,
    reference_ledger_force: ConvertibleToArray | None,
    /,
) -> tuple[
    jnp.dtype,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    axis = _parse_flow_axis(flow_axis)
    dtype = _promoted_real_dtype(
        ("inlet_velocity", inlet_velocity),
        ("outlet_velocity", outlet_velocity),
        ("inlet_pressure", inlet_pressure),
        ("outlet_pressure", outlet_pressure),
        ("inlet_weights", inlet_weights),
        ("outlet_weights", outlet_weights),
        ("density", density),
        ("wall_shear_force", wall_shear_force),
        ("body_force_integral", body_force_integral),
        ("reference_ledger_force", reference_ledger_force),
    )
    axis_unit = _axis_unit_vector(axis, dtype)
    scope = Scope()
    u_in, u_in_finite = _inlet_axial_velocity(inlet_velocity, axis_unit, dtype, scope)
    u_out, u_out_finite = _outlet_axial_velocity(outlet_velocity, axis_unit, dtype, scope)
    p_in = parse(
        _as_real_array(inlet_pressure, dtype, "inlet_pressure"),
        Float[_InletPointDim],
        "inlet_pressure",
        scope=scope,
    )
    p_out = parse(
        _as_real_array(outlet_pressure, dtype, "outlet_pressure"),
        Float[_OutletPointDim],
        "outlet_pressure",
        scope=scope,
    )
    w_in = parse(
        _as_real_array(inlet_weights, dtype, "inlet_weights"),
        Float[_InletPointDim],
        "inlet_weights",
        scope=scope,
    )
    w_out = parse(
        _as_real_array(outlet_weights, dtype, "outlet_weights"),
        Float[_OutletPointDim],
        "outlet_weights",
        scope=scope,
    )
    rho = parse(
        _as_real_array(density, dtype, "density"),
        Float[Scalar],
        "density",
        scope=scope,
    )
    wall_axis, wall_finite = _axial_component(
        wall_shear_force, axis_unit, dtype, "wall_shear_force"
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    if body_force_integral is None:
        body_axis = zero
        body_finite = jnp.asarray(True, dtype=jnp.bool_)
    else:
        body_axis, body_finite = _axial_component(
            body_force_integral, axis_unit, dtype, "body_force_integral"
        )
    return (
        dtype,
        axis_unit,
        u_in,
        u_in_finite,
        u_out,
        u_out_finite,
        p_in,
        p_out,
        w_in,
        w_out,
        rho,
        wall_axis,
        wall_finite,
        body_axis,
        body_finite,
    )


def extract_pipe_momentum_deficit_drag(
    inlet_velocity: ConvertibleToArray,
    outlet_velocity: ConvertibleToArray,
    inlet_pressure: ConvertibleToArray,
    outlet_pressure: ConvertibleToArray,
    inlet_weights: ConvertibleToArray,
    outlet_weights: ConvertibleToArray,
    flow_axis: FlowAxis,
    density: ConvertibleToArray,
    wall_shear_force: ConvertibleToArray,
    /,
    *,
    body_force_integral: ConvertibleToArray | None = None,
    reference_ledger_force: ConvertibleToArray | None = None,
) -> ImmersedDragExtractionResult:
    """Compute steady/quasi-steady axial control-volume drag in a pipe/channel.

    Evaluates the exact axial momentum balance on the fluid between inlet and
    outlet cross-sections aligned with ``flow_axis``:

        F_drag_axis = integral_in (p + rho u_a^2) dA
                    - integral_out (p + rho u_a^2) dA
                    + F_wall_shear_axis
                    + F_body_axis

    where ``wall_shear_force`` is the force exerted by the pipe/channel walls on
    the fluid (negative for stationary walls opposing positive axial flow) and
    ``body_force_integral`` is the total external body force on the fluid.
    """
    (
        dtype,
        axis_unit,
        u_in,
        u_in_finite,
        u_out,
        u_out_finite,
        p_in,
        p_out,
        w_in,
        w_out,
        rho,
        wall_axis,
        wall_finite,
        body_axis,
        body_finite,
    ) = _parse_pipe_inputs(
        inlet_velocity,
        outlet_velocity,
        inlet_pressure,
        outlet_pressure,
        inlet_weights,
        outlet_weights,
        flow_axis,
        density,
        wall_shear_force,
        body_force_integral,
        reference_ledger_force,
    )
    zero = jnp.asarray(0.0, dtype=dtype)

    inlet_pressure_force = _contract("n,n->", w_in, p_in)
    outlet_pressure_force = _contract("n,n->", w_out, p_out)
    inlet_momentum_flux = rho * _contract("n,n,n->", w_in, u_in, u_in)
    outlet_momentum_flux = rho * _contract("n,n,n->", w_out, u_out, u_out)

    pressure_axis = inlet_pressure_force - outlet_pressure_force
    momentum_axis = inlet_momentum_flux - outlet_momentum_flux
    drag_axis = pressure_axis + momentum_axis + wall_axis + body_axis

    force = drag_axis * axis_unit
    torque = jnp.zeros((3,), dtype=dtype)
    pressure_contribution = pressure_axis * axis_unit
    viscous_contribution = jnp.zeros((3,), dtype=dtype)
    momentum_flux_contribution = momentum_axis * axis_unit
    wall_shear_contribution = wall_axis * axis_unit

    if reference_ledger_force is None:
        ledger_residual: Array | None = None
        ledger_finite = jnp.asarray(True, dtype=jnp.bool_)
    else:
        ref_axis, ref_raw_finite = _axial_component(
            reference_ledger_force,
            axis_unit,
            dtype,
            "reference_ledger_force",
        )
        ledger_residual = jnp.abs(drag_axis - ref_axis)
        ledger_finite = ref_raw_finite & jnp.isfinite(ledger_residual)

    finite = (
        u_in_finite
        & u_out_finite
        & jnp.all(jnp.isfinite(p_in))
        & jnp.all(jnp.isfinite(p_out))
        & jnp.all(jnp.isfinite(w_in))
        & jnp.all(jnp.isfinite(w_out))
        & jnp.isfinite(rho)
        & wall_finite
        & body_finite
        & ledger_finite
        & jnp.all(jnp.isfinite(force))
    )
    valid = (
        finite
        & (rho > zero)
        & jnp.all(w_in >= zero)
        & (jnp.sum(w_in) > zero)
        & jnp.all(w_out >= zero)
        & (jnp.sum(w_out) > zero)
    )
    return ImmersedDragExtractionResult(
        force=force,
        torque=torque,
        pressure_contribution=pressure_contribution,
        viscous_contribution=viscous_contribution,
        momentum_flux_contribution=momentum_flux_contribution,
        wall_shear_contribution=wall_shear_contribution,
        ledger_comparison_residual=ledger_residual,
        finite=finite,
        valid=valid,
    )


__all__ = [
    "FlowAxis",
    "ImmersedDragExtractionResult",
    "extract_pipe_momentum_deficit_drag",
    "extract_shell_cauchy_wrench",
]
