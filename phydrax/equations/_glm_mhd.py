#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._fingerprint import canonical_fingerprint
from .._trainable import NonTrainableState
from ..typing import parse
from ._hyperbolic_systems import AbstractAdmissibleSystem, IdealMHDSystem
from ._materials import IdealGasMaterial


GLMCleaningFormulation: TypeAlias = Literal["dedner", "tricco-price"]


@final
class GLMIdealMHDSystem(AbstractAdmissibleSystem, NonTrainableState):
    """Cell-centered ideal MHD with hyperbolic divergence cleaning.

    Supports both the canonical Tricco-Price (2012, 2016) energy-conserving
    variable ``psi_tilde = psi / c_h`` formulation and the classic Dedner et al.
    (2002) ``psi`` formulation.
    """

    ideal: IdealMHDSystem
    cleaning_speed: float = eqx.field(static=True)
    damping_rate: float = eqx.field(static=True)
    cleaning_formulation: GLMCleaningFormulation = eqx.field(static=True)

    def __init__(
        self,
        dimension: int = 3,
        /,
        *,
        material: IdealGasMaterial | None = None,
        cleaning_speed: float = 1.0,
        damping_rate: float = 0.1,
        cleaning_formulation: GLMCleaningFormulation = "tricco-price",
    ) -> None:
        speed = float(cleaning_speed)
        damping = float(damping_rate)
        if (
            not np.isfinite(speed)
            or speed <= 0.0
            or not np.isfinite(damping)
            or damping < 0.0
        ):
            raise ValueError("GLM cleaning controls are invalid.")
        formulation = parse(
            cleaning_formulation, GLMCleaningFormulation, "cleaning_formulation"
        )
        ideal = IdealMHDSystem(dimension, material=material)
        self.ideal = ideal
        self.dimension = ideal.dimension
        self.cleaning_speed = speed
        self.damping_rate = damping
        self.cleaning_formulation = formulation
        self.component_names = ideal.component_names + ("glm_scalar",)
        self.system_id = canonical_fingerprint(
            {
                "kind": "glm-ideal-mhd-system",
                "ideal": ideal.system_id,
                "cleaning_speed": speed,
                "damping_rate": damping,
                "cleaning_formulation": formulation,
            }
        )

    def _validate_axis(self, axis: int, /) -> int:
        axis_ = int(axis)
        if not 0 <= axis_ < self.dimension:
            raise ValueError("GLM-MHD flux axis is out of range.")
        return axis_

    def _resolve_cleaning_speed(
        self, state: Array, cleaning_speed: ArrayLike | None, /
    ) -> Array:
        if cleaning_speed is None:
            return jnp.broadcast_to(
                jnp.asarray(self.cleaning_speed, dtype=state.dtype),
                state.shape[:-1],
            )
        speed = jnp.asarray(cleaning_speed, dtype=state.dtype)
        return jnp.broadcast_to(speed, state.shape[:-1])

    def conserved_to_primitive(self, state: Array, /) -> Array:
        value = jnp.asarray(state)
        return jnp.concatenate(
            (self.ideal.conserved_to_primitive(value[..., :8]), value[..., 8:9]),
            axis=-1,
        )

    def primitive_to_conserved(self, primitive: Array, /) -> Array:
        value = jnp.asarray(primitive)
        return jnp.concatenate(
            (self.ideal.primitive_to_conserved(value[..., :8]), value[..., 8:9]),
            axis=-1,
        )

    def physical_flux(self, state: Array, axis: int, args: object = None, /) -> Array:
        value = jnp.asarray(state)
        axis_ = self._validate_axis(axis)
        base = self.ideal.physical_flux(value[..., :8], axis_, args)
        scalar = value[..., 8]
        normal_magnetic = value[..., 5 + axis_]
        speed = jnp.asarray(self.cleaning_speed, dtype=value.dtype)
        match self.cleaning_formulation:
            case "tricco-price":
                base = base.at[..., 5 + axis_].add(speed * scalar)
                psi_flux = speed * normal_magnetic
            case "dedner":
                base = base.at[..., 5 + axis_].add(scalar)
                psi_flux = (speed * speed) * normal_magnetic
            case unknown:
                assert_never(unknown)
        return jnp.concatenate((base, psi_flux[..., None]), axis=-1)

    def max_wave_speed(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: object = None,
        /,
    ) -> Array:
        axis_ = self._validate_axis(axis)
        ideal_speed = self.ideal.max_wave_speed(
            jnp.asarray(left)[..., :8],
            jnp.asarray(right)[..., :8],
            axis_,
            args,
        )
        return jnp.maximum(
            ideal_speed, jnp.asarray(self.cleaning_speed, dtype=ideal_speed.dtype)
        )

    def signal_bounds(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: object = None,
        /,
    ) -> tuple[Array, Array]:
        speed = self.max_wave_speed(left, right, axis, args)
        return -speed, speed

    def normal_signal_bounds(
        self,
        left: Array,
        right: Array,
        unit_normal: Array,
        args: object = None,
        /,
    ) -> tuple[Array, Array]:
        lower, upper = self.ideal.normal_signal_bounds(
            jnp.asarray(left)[..., :8],
            jnp.asarray(right)[..., :8],
            unit_normal,
            args,
        )
        speed = jnp.asarray(self.cleaning_speed, dtype=lower.dtype)
        return jnp.minimum(lower, -speed), jnp.maximum(upper, speed)

    def local_cleaning_speed(
        self,
        state: Array,
        /,
        *,
        minimum_speed: float | None = None,
    ) -> Array:
        """Return the local fast magnetosonic speed across active spatial axes."""
        value = jnp.asarray(state)
        mhd = value[..., :8]
        speed = self.ideal.max_wave_speed(mhd, mhd, 0)
        for axis in range(1, self.dimension):
            speed = jnp.maximum(speed, self.ideal.max_wave_speed(mhd, mhd, axis))
        if minimum_speed is not None:
            floor = float(minimum_speed)
            if not np.isfinite(floor) or floor <= 0.0:
                raise ValueError("minimum_speed must be finite and positive.")
            speed = jnp.maximum(speed, jnp.asarray(floor, dtype=speed.dtype))
        return speed

    def cleaning_energy(
        self,
        state: Array,
        /,
        *,
        cleaning_speed: ArrayLike | None = None,
    ) -> Array:
        """Return the cleaning scalar energy density ``0.5 * (psi / c_h)**2``."""
        value = jnp.asarray(state)
        half = jnp.asarray(0.5, dtype=value.dtype)
        match self.cleaning_formulation:
            case "tricco-price":
                return half * value[..., 8] ** 2
            case "dedner":
                speed = self._resolve_cleaning_speed(value, cleaning_speed)
                return half * (value[..., 8] / speed) ** 2
            case unknown:
                assert_never(unknown)

    def magnetic_cleaning_energy(
        self,
        state: Array,
        /,
        *,
        cleaning_speed: ArrayLike | None = None,
    ) -> Array:
        """Return combined magnetic and cleaning energy ``0.5*B^2 + 0.5*(psi/c_h)^2``."""
        value = jnp.asarray(state)
        half = jnp.asarray(0.5, dtype=value.dtype)
        magnetic = half * jnp.sum(value[..., 5:8] ** 2, axis=-1)
        return magnetic + self.cleaning_energy(value, cleaning_speed=cleaning_speed)

    def cleaning_eigensystem(
        self,
        axis: int,
        /,
        *,
        cleaning_speed: ArrayLike | None = None,
        dtype: DTypeLike = jnp.float64,
    ) -> tuple[Array, Array, Array]:
        """Return exact ``(left, right, eigenvalues)`` for the 2x2 cleaning block."""
        self._validate_axis(axis)
        resolved_dtype = jnp.dtype(dtype)
        speed = (
            jnp.asarray(self.cleaning_speed, dtype=resolved_dtype)
            if cleaning_speed is None
            else jnp.asarray(cleaning_speed, dtype=resolved_dtype)
        )
        ones = jnp.ones(speed.shape, dtype=resolved_dtype)
        eigenvalues = jnp.stack((-speed, speed), axis=-1)
        match self.cleaning_formulation:
            case "tricco-price":
                scale = jnp.asarray(np.sqrt(0.5), dtype=resolved_dtype)
                right = scale * jnp.stack(
                    (
                        jnp.stack((ones, ones), axis=-1),
                        jnp.stack((-ones, ones), axis=-1),
                    ),
                    axis=-2,
                )
                left = jnp.swapaxes(right, -1, -2)
                return left, right, eigenvalues
            case "dedner":
                half = jnp.asarray(0.5, dtype=resolved_dtype)
                inv_speed = jnp.reciprocal(speed)
                right = jnp.stack(
                    (
                        jnp.stack((ones, ones), axis=-1),
                        jnp.stack((-speed, speed), axis=-1),
                    ),
                    axis=-2,
                )
                left = half * jnp.stack(
                    (
                        jnp.stack((ones, -inv_speed), axis=-1),
                        jnp.stack((ones, inv_speed), axis=-1),
                    ),
                    axis=-2,
                )
                return left, right, eigenvalues
            case unknown:
                assert_never(unknown)

    def cleaning_interface_flux(
        self,
        left: Array,
        right: Array,
        axis: int,
        /,
        *,
        left_speed: ArrayLike | None = None,
        right_speed: ArrayLike | None = None,
        upwind: bool = True,
    ) -> tuple[Array, Array]:
        """Return interface cleaning fluxes across a possibly discontinuous ``c_h`` jump.

        Under ``tricco-price``, returns ``(psi_star, b_star)`` where ``psi_star`` is
        the conservative flux of ``B_axis`` and ``b_star`` is the interface normal
        magnetic field multiplying ``-c_h`` in ``d(psi/c_h)/dt + c_h div(B)``.
        Under ``dedner``, returns conservative ``(b_flux, psi_flux)``.
        """
        axis_ = self._validate_axis(axis)
        left_ = jnp.asarray(left)
        right_ = jnp.asarray(right)
        b_left = left_[..., 5 + axis_]
        b_right = right_[..., 5 + axis_]
        s_left = left_[..., 8]
        s_right = right_[..., 8]
        c_left = self._resolve_cleaning_speed(left_, left_speed)
        c_right = self._resolve_cleaning_speed(right_, right_speed)
        half = jnp.asarray(0.5, dtype=left_.dtype)
        match self.cleaning_formulation:
            case "tricco-price":
                psi_left = c_left * s_left
                psi_right = c_right * s_right
                if upwind:
                    c_sum = c_left + c_right
                    psi_star = (
                        c_right * psi_left
                        + c_left * psi_right
                        - c_left * c_right * (b_right - b_left)
                    ) / c_sum
                    b_star = (
                        c_left * b_left + c_right * b_right - (psi_right - psi_left)
                    ) / c_sum
                    return psi_star, b_star
                return half * (psi_left + psi_right), half * (b_left + b_right)
            case "dedner":
                b_flux = half * (s_left + s_right)
                psi_flux = half * (c_left * c_left * b_left + c_right * c_right * b_right)
                if upwind:
                    c_max = jnp.maximum(c_left, c_right)
                    b_flux = b_flux - half * c_max * (b_right - b_left)
                    psi_flux = psi_flux - half * c_max * (s_right - s_left)
                return b_flux, psi_flux
            case unknown:
                assert_never(unknown)

    def damping_source(
        self,
        state: Array,
        /,
        *,
        velocity_divergence: ArrayLike | None = None,
        cleaning_speed: ArrayLike | None = None,
    ) -> Array:
        """Return the GLM parabolic damping and Tricco-Price compression source.

        Under ``tricco-price``, evaluates:
        ``-(damping_rate * c_h / c_{h,ref}) * (psi / c_h) - 0.5 * (psi / c_h) * div(v)``
        (corresponding to ``-(c_h / c_r) * psi_tilde - 0.5 * psi_tilde * div(v)``
        with damping length ``c_r = c_p^2 / c_h``).
        """
        value = jnp.asarray(state)
        scalar = value[..., 8]
        speed = self._resolve_cleaning_speed(value, cleaning_speed)
        ratio = speed / jnp.asarray(self.cleaning_speed, dtype=value.dtype)
        damping = jnp.asarray(self.damping_rate, dtype=value.dtype)
        match self.cleaning_formulation:
            case "tricco-price":
                rate = -(damping * ratio) * scalar
                if velocity_divergence is not None:
                    div_v = jnp.broadcast_to(
                        jnp.asarray(velocity_divergence, dtype=value.dtype),
                        scalar.shape,
                    )
                    rate = rate - jnp.asarray(0.5, dtype=value.dtype) * scalar * div_v
            case "dedner":
                rate = -(damping * ratio * ratio) * scalar
            case unknown:
                assert_never(unknown)
        source = jnp.zeros_like(value)
        return source.at[..., 8].set(rate)

    def cleaning_rate(
        self,
        state: Array,
        spacing: tuple[float, ...] | ArrayLike,
        /,
        *,
        cleaning_speed: ArrayLike | None = None,
        velocity_divergence: ArrayLike | None = None,
        upwind: bool = True,
        periodic: bool = True,
    ) -> Array:
        """Evaluate the semi-discrete GLM cleaning rate on a uniform grid."""
        value = jnp.asarray(state)
        if value.ndim != self.dimension + 1 or value.shape[-1] != 9:
            raise ValueError(
                "GLM-MHD cleaning_rate requires shape (*grid_shape, 9) matching system dimension."
            )
        spacing_is_traced = any(
            isinstance(leaf, jax_core.Tracer)
            for leaf in jax.tree_util.tree_leaves(spacing)
        )
        spacing_arr = jnp.asarray(spacing, dtype=value.dtype)
        if spacing_arr.ndim != 1 or spacing_arr.shape[0] != self.dimension:
            raise ValueError("Grid spacing must be finite and positive along every axis.")
        if not spacing_is_traced and not isinstance(spacing_arr, jax_core.Tracer):
            spacing_host = np.asarray(spacing_arr, dtype=np.float64)
            if np.any(~np.isfinite(spacing_host)) or np.any(spacing_host <= 0.0):
                raise ValueError(
                    "Grid spacing must be finite and positive along every axis."
                )
        speed = self._resolve_cleaning_speed(value, cleaning_speed)
        rate = jnp.zeros_like(value)
        zero = jnp.asarray(0.0, dtype=value.dtype)
        one = jnp.asarray(1.0, dtype=value.dtype)
        nan_val = jnp.asarray(jnp.nan, dtype=value.dtype)
        for axis in range(self.dimension):
            dx = spacing_arr[axis]
            valid_dx = jnp.isfinite(dx) & (dx > zero)
            inv_dx = jnp.where(
                valid_dx,
                jnp.reciprocal(jnp.where(valid_dx, dx, one)),
                nan_val,
            )
            if periodic:
                right_state = jnp.roll(value, shift=-1, axis=axis)
                right_speed = jnp.roll(speed, shift=-1, axis=axis)
                f_b_right, f_s_right = self.cleaning_interface_flux(
                    value,
                    right_state,
                    axis,
                    left_speed=speed,
                    right_speed=right_speed,
                    upwind=upwind,
                )
                f_b_left = jnp.roll(f_b_right, shift=1, axis=axis)
                f_s_left = jnp.roll(f_s_right, shift=1, axis=axis)
            else:
                pad_state = [(0, 0)] * value.ndim
                pad_state[axis] = (1, 1)
                padded_state = jnp.pad(value, pad_state, mode="edge")
                pad_speed = [(0, 0)] * speed.ndim
                pad_speed[axis] = (1, 1)
                padded_speed = jnp.pad(speed, pad_speed, mode="edge")
                left_slice = [slice(None)] * value.ndim
                right_slice = [slice(None)] * value.ndim
                left_slice[axis] = slice(0, -1)
                right_slice[axis] = slice(1, None)
                f_b_all, f_s_all = self.cleaning_interface_flux(
                    padded_state[tuple(left_slice)],
                    padded_state[tuple(right_slice)],
                    axis,
                    left_speed=padded_speed[tuple(left_slice[:-1])],
                    right_speed=padded_speed[tuple(right_slice[:-1])],
                    upwind=upwind,
                )
                face_left = [slice(None)] * f_b_all.ndim
                face_right = [slice(None)] * f_b_all.ndim
                face_left[axis] = slice(0, -1)
                face_right[axis] = slice(1, None)
                f_b_left = f_b_all[tuple(face_left)]
                f_b_right = f_b_all[tuple(face_right)]
                f_s_left = f_s_all[tuple(face_left)]
                f_s_right = f_s_all[tuple(face_right)]
            d_b = -(f_b_right - f_b_left) * inv_dx
            match self.cleaning_formulation:
                case "tricco-price":
                    d_s = -speed * (f_s_right - f_s_left) * inv_dx
                case "dedner":
                    d_s = -(f_s_right - f_s_left) * inv_dx
                case unknown:
                    assert_never(unknown)
            rate = rate.at[..., 5 + axis].add(d_b)
            rate = rate.at[..., 8].add(d_s)
        return rate + self.damping_source(
            value,
            velocity_divergence=velocity_divergence,
            cleaning_speed=speed,
        )

    def admissible(self, state: Array, /) -> Array:
        value = jnp.asarray(state)
        return self.ideal.admissible(value[..., :8]) & jnp.isfinite(value[..., 8])

    def reflect_state(self, state: Array, axis: int, /) -> Array:
        reflected = self.ideal.reflect_state(jnp.asarray(state)[..., :8], axis)
        return jnp.concatenate((reflected, jnp.asarray(state)[..., 8:9]), axis=-1)


__all__ = ["GLMCleaningFormulation", "GLMIdealMHDSystem"]
