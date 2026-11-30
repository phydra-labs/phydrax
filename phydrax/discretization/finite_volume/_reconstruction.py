#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from typing import Any, assert_never, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._differentiation import BranchDifferentiationPolicy, ComponentAuthority
from ..._fingerprint import canonical_fingerprint
from ..._model import AbstractComponentSlot
from ..._trainable import NonTrainableState
from ...typing import parse
from ._high_resolution import (
    CharacteristicReconstructionPlan,
    CharacteristicSystem,
    HighResolutionMethod,
    HighResolutionReconstructionPlan,
    NonuniformWENOReconstructionPlan,
)
from ._weno import WENOOrder, WENOReconstructionPlan


MUSCLSpacingMode: TypeAlias = Literal["physical", "index"]
ReconstructionVariableSpace: TypeAlias = Literal["conserved", "primitive"]


def _move_front(value: ArrayLike, axis: int, /) -> Array:
    array = jnp.asarray(value)
    if not 0 <= int(axis) < array.ndim - 1:
        raise ValueError("Reconstruction axis must be a spatial state axis.")
    return jnp.moveaxis(array, int(axis), 0)


def _restore_axis(value: Array, axis: int, /) -> Array:
    return jnp.moveaxis(value, 0, int(axis))


def _boundary_layer(value: ArrayLike, interior: Array, /) -> Array:
    layer = jnp.asarray(value)
    expected = interior.shape[1:]
    if layer.shape == () or layer.shape == (interior.shape[-1],):
        return jnp.broadcast_to(layer, expected)
    if layer.shape != expected:
        raise ValueError(f"Boundary layer must have shape {expected}.")
    return layer


class AbstractFaceReconstructionPlan(AbstractComponentSlot):
    """Neutral slot of cell-average to directional left/right face traces."""

    component_authority: ClassVar[ComponentAuthority] = ComponentAuthority.DISCRETIZATION
    slot_semantic_id: ClassVar[str] = "discretization.face-reconstruction"

    formal_order: int = eqx.field(static=True)
    ghost_width: int = eqx.field(static=True)
    differentiability: BranchDifferentiationPolicy = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @abc.abstractmethod
    def reconstruct_axis(
        self,
        state: ArrayLike,
        axis: int,
        /,
        *,
        periodic: bool,
        lower_exterior: ArrayLike | None = None,
        upper_exterior: ArrayLike | None = None,
        cell_widths: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        raise NotImplementedError


class PiecewiseConstantReconstruction(
    AbstractFaceReconstructionPlan,
    NonTrainableState,
):
    """First-order Godunov traces from cell averages."""

    def __init__(self) -> None:
        self.formal_order = 1
        self.ghost_width = 1
        self.differentiability = BranchDifferentiationPolicy.SMOOTH
        self.plan_id = canonical_fingerprint({"kind": "piecewise-constant-fv"})

    def reconstruct_axis(
        self,
        state: ArrayLike,
        axis: int,
        /,
        *,
        periodic: bool,
        lower_exterior: ArrayLike | None = None,
        upper_exterior: ArrayLike | None = None,
        cell_widths: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        del cell_widths
        values = _move_front(state, axis)
        if periodic:
            return _restore_axis(jnp.roll(values, 1, axis=0), axis), jnp.asarray(state)
        if lower_exterior is None or upper_exterior is None:
            raise ValueError("Bounded reconstruction requires both exterior states.")
        lower = _boundary_layer(lower_exterior, values)[None, ...]
        upper = _boundary_layer(upper_exterior, values)[None, ...]
        left = jnp.concatenate((lower, values), axis=0)
        right = jnp.concatenate((values, upper), axis=0)
        return _restore_axis(left, axis), _restore_axis(right, axis)


class AbstractSlopeLimiter(AbstractComponentSlot):
    """Neutral slot of a two-slope nonlinear limiter."""

    component_authority: ClassVar[ComponentAuthority] = ComponentAuthority.DISCRETIZATION
    slot_semantic_id: ClassVar[str] = "discretization.slope-limiter"

    limiter_id: str = eqx.field(static=True)
    differentiability: BranchDifferentiationPolicy = eqx.field(static=True)

    @abc.abstractmethod
    def limit(self, backward: Array, forward: Array, /) -> Array:
        raise NotImplementedError


def _same_sign_minimum(left: Array, right: Array, /) -> Array:
    same = left * right > 0.0
    return jnp.where(
        same,
        jnp.sign(left) * jnp.minimum(jnp.abs(left), jnp.abs(right)),
        0.0,
    )


def _van_albada_ratio(backward: Array, forward: Array, epsilon: float, /) -> Array:
    eps_sq = jnp.asarray(epsilon, dtype=backward.dtype) ** 2
    numerator = (forward**2 + eps_sq) * backward + (backward**2 + eps_sq) * forward
    denominator = backward**2 + forward**2 + 2.0 * eps_sq
    safe_denominator = jnp.maximum(
        denominator,
        jnp.asarray(jnp.finfo(backward.dtype).tiny, dtype=backward.dtype),
    )
    return numerator / safe_denominator


class UnlimitedLimiter(AbstractSlopeLimiter, NonTrainableState):
    """Centered smooth-solution slope without nonlinear limiting."""

    def __init__(self) -> None:
        self.limiter_id = canonical_fingerprint({"kind": "unlimited-centered"})
        self.differentiability = BranchDifferentiationPolicy.SMOOTH

    def limit(self, backward: Array, forward: Array, /) -> Array:
        return 0.5 * (backward + forward)


class MinmodLimiter(AbstractSlopeLimiter, NonTrainableState):
    def __init__(self) -> None:
        self.limiter_id = canonical_fingerprint({"kind": "minmod"})
        self.differentiability = BranchDifferentiationPolicy.FROZEN_DECISION

    def limit(self, backward: Array, forward: Array, /) -> Array:
        return _same_sign_minimum(backward, forward)


class MCLimiter(AbstractSlopeLimiter, NonTrainableState):
    def __init__(self) -> None:
        self.limiter_id = canonical_fingerprint({"kind": "monotonized-central"})
        self.differentiability = BranchDifferentiationPolicy.FROZEN_DECISION

    def limit(self, backward: Array, forward: Array, /) -> Array:
        centered = 0.5 * (backward + forward)
        return _same_sign_minimum(
            centered,
            _same_sign_minimum(2.0 * backward, 2.0 * forward),
        )


class VanLeerLimiter(AbstractSlopeLimiter, NonTrainableState):
    def __init__(self) -> None:
        self.limiter_id = canonical_fingerprint({"kind": "van-leer"})
        self.differentiability = BranchDifferentiationPolicy.FROZEN_DECISION

    def limit(self, backward: Array, forward: Array, /) -> Array:
        denominator = backward + forward
        harmonic = (
            2.0 * backward * forward / jnp.where(denominator == 0.0, 1.0, denominator)
        )
        return jnp.where(backward * forward > 0.0, harmonic, 0.0)


class SuperbeeLimiter(AbstractSlopeLimiter, NonTrainableState):
    def __init__(self) -> None:
        self.limiter_id = canonical_fingerprint({"kind": "superbee"})
        self.differentiability = BranchDifferentiationPolicy.FROZEN_DECISION

    def limit(self, backward: Array, forward: Array, /) -> Array:
        first = _same_sign_minimum(2.0 * backward, forward)
        second = _same_sign_minimum(backward, 2.0 * forward)
        return jnp.where(jnp.abs(first) >= jnp.abs(second), first, second)


@final
class VanAlbadaLimiter(AbstractSlopeLimiter, NonTrainableState):
    """Clipped TVD van Albada slope limiter."""

    epsilon: float = eqx.field(static=True)

    def __init__(self, epsilon: float = 1e-12) -> None:
        eps = float(epsilon)
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError("VanAlbadaLimiter epsilon must be finite and positive.")
        self.epsilon = eps
        self.differentiability = BranchDifferentiationPolicy.FROZEN_DECISION
        self.limiter_id = canonical_fingerprint({"kind": "van-albada", "epsilon": eps})

    def limit(self, backward: Array, forward: Array, /) -> Array:
        return jnp.where(
            backward * forward > 0.0,
            _van_albada_ratio(backward, forward, self.epsilon),
            0.0,
        )


@final
class SmoothVanAlbadaLimiter(AbstractSlopeLimiter, NonTrainableState):
    """Unclipped smooth van Albada limiter with continuous derivatives."""

    epsilon: float = eqx.field(static=True)

    def __init__(self, epsilon: float = 1e-6) -> None:
        eps = float(epsilon)
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                "SmoothVanAlbadaLimiter epsilon must be finite and positive."
            )
        self.epsilon = eps
        self.differentiability = BranchDifferentiationPolicy.SMOOTH
        self.limiter_id = canonical_fingerprint(
            {"kind": "smooth-van-albada", "epsilon": eps}
        )

    def limit(self, backward: Array, forward: Array, /) -> Array:
        return _van_albada_ratio(backward, forward, self.epsilon)


class MUSCLReconstruction(AbstractFaceReconstructionPlan):
    """Piecewise-linear reconstruction with a TVD or smooth slope limiter."""

    limiter: AbstractSlopeLimiter
    spacing_mode: MUSCLSpacingMode = eqx.field(static=True)
    variable_space: ReconstructionVariableSpace = eqx.field(static=True)

    def __init__(
        self,
        limiter: AbstractSlopeLimiter | None = None,
        /,
        *,
        spacing_mode: MUSCLSpacingMode = "physical",
        variable_space: ReconstructionVariableSpace = "conserved",
    ) -> None:
        limiter_ = MCLimiter() if limiter is None else limiter
        if not isinstance(limiter_, AbstractSlopeLimiter):
            raise TypeError("MUSCL limiter must be an AbstractSlopeLimiter.")
        spacing = parse(spacing_mode, MUSCLSpacingMode, "spacing_mode")
        space = parse(variable_space, ReconstructionVariableSpace, "variable_space")
        self.limiter = limiter_
        self.spacing_mode = spacing
        self.variable_space = space
        self.formal_order = 2
        self.ghost_width = 2
        self.differentiability = limiter_.differentiability
        self.plan_id = canonical_fingerprint(
            {
                "kind": "muscl-fv",
                "limiter": limiter_.limiter_id,
                "spacing_mode": spacing,
                "variable_space": space,
            }
        )

    def reconstruct_axis(
        self,
        state: ArrayLike,
        axis: int,
        /,
        *,
        periodic: bool,
        lower_exterior: ArrayLike | None = None,
        upper_exterior: ArrayLike | None = None,
        cell_widths: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        values = _move_front(state, axis)
        count = values.shape[0]
        if periodic:
            lower: Array | None = None
            upper: Array | None = None
            previous = jnp.roll(values, 1, axis=0)
            following = jnp.roll(values, -1, axis=0)
        else:
            if lower_exterior is None or upper_exterior is None:
                raise ValueError("Bounded MUSCL reconstruction requires exterior states.")
            lower = _boundary_layer(lower_exterior, values)[None, ...]
            upper = _boundary_layer(upper_exterior, values)[None, ...]
            previous = jnp.concatenate((lower, values[:-1]), axis=0)
            following = jnp.concatenate((values[1:], upper), axis=0)
        match self.spacing_mode:
            case "index":
                backward = values - previous
                forward = following - values
                slope = self.limiter.limit(backward, forward)
                lower_trace = values - 0.5 * slope
                upper_trace = values + 0.5 * slope
            case "physical":
                widths = (
                    jnp.ones((count,), dtype=values.dtype)
                    if cell_widths is None
                    else jnp.asarray(cell_widths, dtype=values.dtype).reshape((count,))
                )
                width_shape = (count,) + (1,) * (values.ndim - 1)
                widths_broadcast = widths.reshape(width_shape)
                if periodic:
                    backward_distance = 0.5 * (widths + jnp.roll(widths, 1))
                    forward_distance = 0.5 * (widths + jnp.roll(widths, -1))
                else:
                    backward_distance = jnp.concatenate(
                        (widths[:1], 0.5 * (widths[1:] + widths[:-1]))
                    )
                    forward_distance = jnp.concatenate(
                        (0.5 * (widths[:-1] + widths[1:]), widths[-1:])
                    )
                backward = (values - previous) / backward_distance.reshape(width_shape)
                forward = (following - values) / forward_distance.reshape(width_shape)
                slope = self.limiter.limit(backward, forward)
                lower_trace = values - 0.5 * widths_broadcast * slope
                upper_trace = values + 0.5 * widths_broadcast * slope
            case invalid:
                assert_never(invalid)
        if periodic:
            left = jnp.roll(upper_trace, 1, axis=0)
            right = lower_trace
        else:
            if lower is None or upper is None:
                raise RuntimeError("Bounded MUSCL reconstruction missing exterior.")
            left = jnp.concatenate((lower, upper_trace), axis=0)
            right = jnp.concatenate((lower_trace, upper), axis=0)
        return _restore_axis(left, axis), _restore_axis(right, axis)


@final
class KappaReconstruction(AbstractFaceReconstructionPlan, NonTrainableState):
    """Smooth one-parameter van Leer kappa reconstruction in index space."""

    kappa: float = eqx.field(static=True)
    variable_space: ReconstructionVariableSpace = eqx.field(static=True)

    def __init__(
        self,
        kappa: float = 1.0 / 3.0,
        /,
        *,
        variable_space: ReconstructionVariableSpace = "conserved",
    ) -> None:
        kappa_ = float(kappa)
        if not np.isfinite(kappa_) or kappa_ < -1.0 or kappa_ > 1.0:
            raise ValueError("KappaReconstruction kappa must be finite in [-1.0, 1.0].")
        space = parse(variable_space, ReconstructionVariableSpace, "variable_space")
        self.kappa = kappa_
        self.variable_space = space
        self.formal_order = 3 if abs(kappa_ - 1.0 / 3.0) <= 1e-12 else 2
        self.ghost_width = 2
        self.differentiability = BranchDifferentiationPolicy.SMOOTH
        self.plan_id = canonical_fingerprint(
            {
                "kind": "kappa-fv",
                "kappa": kappa_,
                "variable_space": space,
            }
        )

    def reconstruct_axis(
        self,
        state: ArrayLike,
        axis: int,
        /,
        *,
        periodic: bool,
        lower_exterior: ArrayLike | None = None,
        upper_exterior: ArrayLike | None = None,
        cell_widths: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        del cell_widths
        values = _move_front(state, axis)
        if periodic:
            lower: Array | None = None
            upper: Array | None = None
            previous = jnp.roll(values, 1, axis=0)
            following = jnp.roll(values, -1, axis=0)
        else:
            if lower_exterior is None or upper_exterior is None:
                raise ValueError("Bounded kappa reconstruction requires exterior states.")
            lower = _boundary_layer(lower_exterior, values)[None, ...]
            upper = _boundary_layer(upper_exterior, values)[None, ...]
            previous = jnp.concatenate((lower, values[:-1]), axis=0)
            following = jnp.concatenate((values[1:], upper), axis=0)
        backward = values - previous
        forward = following - values
        lower_trace = values - 0.25 * (
            (1.0 + self.kappa) * backward + (1.0 - self.kappa) * forward
        )
        upper_trace = values + 0.25 * (
            (1.0 - self.kappa) * backward + (1.0 + self.kappa) * forward
        )
        if periodic:
            left = jnp.roll(upper_trace, 1, axis=0)
            right = lower_trace
        else:
            if lower is None or upper is None:
                raise RuntimeError("Bounded kappa reconstruction missing exterior.")
            left = jnp.concatenate((lower, upper_trace), axis=0)
            right = jnp.concatenate((lower_trace, upper), axis=0)
        return _restore_axis(left, axis), _restore_axis(right, axis)


def reconstruct_ghosted_axis(
    reconstruction: Any,
    ghosted_state: ArrayLike,
    axis: int,
    /,
    *,
    interior_cell_count: int,
    ghost_depth: int,
    periodic: bool,
    axis_coordinates: ArrayLike,
    cell_widths: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Reconstruct canonical faces exclusively from prepared ghosted cells."""
    values = _move_front(ghosted_state, axis)
    coordinates = jnp.asarray(axis_coordinates)
    if coordinates.shape != (values.shape[0],):
        raise ValueError("Ghosted axis coordinates must match ghosted cell count.")
    if isinstance(reconstruction, AbstractFaceReconstructionPlan):
        if cell_widths is not None:
            widths = jnp.asarray(cell_widths, dtype=coordinates.dtype)
            if widths.shape != (values.shape[0],):
                raise ValueError("Ghosted cell widths must match ghosted cell count.")
        else:
            differences = coordinates[1:] - coordinates[:-1]
            widths = jnp.concatenate(
                (
                    differences[:1],
                    0.5 * (differences[:-1] + differences[1:]),
                    differences[-1:],
                )
            )
        left, right = reconstruction.reconstruct_axis(
            _restore_axis(values, axis),
            axis,
            periodic=False,
            lower_exterior=values[0],
            upper_exterior=values[-1],
            cell_widths=widths,
        )
        left_front = _move_front(left, axis)
        right_front = _move_front(right, axis)
        stop = ghost_depth + interior_cell_count + (0 if periodic else 1)
        return (
            _restore_axis(left_front[ghost_depth:stop], axis),
            _restore_axis(right_front[ghost_depth:stop], axis),
        )
    reconstructed = reconstruction.reconstruct(values)
    if isinstance(reconstruction, CharacteristicReconstructionPlan):
        left_right, right_right, _ = reconstructed
    else:
        left_right, right_right = reconstructed
    start = ghost_depth - 1
    stop = start + interior_cell_count + (0 if periodic else 1)
    return (
        _restore_axis(left_right[start:stop], axis),
        _restore_axis(right_right[start:stop], axis),
    )


__all__ = [
    "AbstractFaceReconstructionPlan",
    "AbstractSlopeLimiter",
    "CharacteristicReconstructionPlan",
    "CharacteristicSystem",
    "HighResolutionMethod",
    "HighResolutionReconstructionPlan",
    "KappaReconstruction",
    "MCLimiter",
    "MUSCLReconstruction",
    "MUSCLSpacingMode",
    "MinmodLimiter",
    "NonuniformWENOReconstructionPlan",
    "PiecewiseConstantReconstruction",
    "ReconstructionVariableSpace",
    "SmoothVanAlbadaLimiter",
    "reconstruct_ghosted_axis",
    "SuperbeeLimiter",
    "UnlimitedLimiter",
    "VanAlbadaLimiter",
    "VanLeerLimiter",
    "WENOOrder",
    "WENOReconstructionPlan",
]
