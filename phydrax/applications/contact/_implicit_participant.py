# Copyright © 2026 PHYDRA, Inc. All rights reserved.
from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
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
from ...discretization.contact._guarantee import (
    ContactGuaranteeEvidence,
    ContactGuaranteeLevel,
)
from ...discretization.contact._participant import AbstractContactParticipant
from ...ein import contract
from ...linalg import (
    AbstractLinearOperator,
    AbstractVectorSpace,
    ArraySpace,
    determinant_small_linear,
    FunctionLinearOperator,
    SmallLinearSolvePlan,
)
from ...typing import checked, parse


type ContactMeritMode = Literal["automatic", "potential", "residual"]
type MPMContactCoordinateSystem = Literal["cartesian", "axisymmetric"]
type MPMContactVolumetricMode = Literal["standard", "f-bar"]


@final
class ContactParticipantEvaluation(StrictModule):
    residual: PyTree[Array]
    trial_history: PyTree[Array]
    potential_energy: Array | None
    successful: Array
    admissible: Array
    tangent_successful: Array
    potential_consistency_checked: Array
    potential_consistency_defect: Array
    suggested_step: Array
    status_code: Array
    diagnostics: Mapping[str, Array]

    @checked
    def __init__(
        self,
        residual: PyTree[Array],
        trial_history: PyTree[Array],
        potential_energy: ArrayLike | None,
        successful: ArrayLike,
        admissible: ArrayLike,
        tangent_successful: ArrayLike,
        potential_consistency_checked: ArrayLike,
        potential_consistency_defect: ArrayLike,
        suggested_step: ArrayLike,
        status_code: ArrayLike,
        diagnostics: Mapping[str, ArrayLike],
    ) -> None:
        leaves = jax.tree.leaves(residual)
        if not leaves:
            raise ValueError("Contact participant residual must contain array leaves.")
        dtype = leaves[0].real.dtype
        success = jnp.asarray(successful, dtype=jnp.bool_)
        domain = jnp.asarray(admissible, dtype=jnp.bool_)
        tangent = jnp.asarray(tangent_successful, dtype=jnp.bool_)
        consistency = jnp.asarray(potential_consistency_checked, dtype=jnp.bool_)
        defect = jnp.asarray(potential_consistency_defect, dtype=dtype)
        suggestion = jnp.asarray(suggested_step, dtype=dtype)
        status = jnp.asarray(status_code, dtype=jnp.int32)
        potential = (
            None
            if potential_energy is None
            else jnp.asarray(potential_energy, dtype=dtype)
        )
        if any(
            value.shape != ()
            for value in (
                success,
                domain,
                tangent,
                consistency,
                defect,
                suggestion,
                status,
            )
        ):
            raise ValueError("Contact participant decision evidence must be scalar.")
        if potential is not None and potential.shape != ():
            raise ValueError("Contact participant potential must be scalar or None.")
        self.residual = residual
        self.trial_history = trial_history
        self.potential_energy = potential
        self.successful = success
        self.admissible = domain
        self.tangent_successful = tangent
        self.potential_consistency_checked = consistency
        self.potential_consistency_defect = defect
        self.suggested_step = suggestion
        self.status_code = status
        self.diagnostics = {
            name: jnp.asarray(value) for name, value in diagnostics.items()
        }


@final
class ContactParticipantStepLimit(StrictModule):
    maximum_step: Array
    successful: Array
    conservative: Array
    guarantee: ContactGuaranteeEvidence
    reason_code: Array
    limiting_feature_key: Array
    participant_id: str = eqx.field(static=True)


@final
class ContactKinematicLinearization(StrictModule):
    positions: Array
    tangent: AbstractLinearOperator
    participant_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)


class AbstractImplicitContactParticipant(StrictModule, NonTrainableState):
    @property
    @abc.abstractmethod
    def dof_space(self) -> AbstractVectorSpace:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def participant_id(self) -> str:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def has_potential(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def evaluate(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantEvaluation:
        raise NotImplementedError

    @abc.abstractmethod
    def residual_jvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> PyTree[Array]:
        raise NotImplementedError

    @abc.abstractmethod
    def potential(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array | None:
        raise NotImplementedError

    @abc.abstractmethod
    def potential_hvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> PyTree[Array] | None:
        raise NotImplementedError

    @abc.abstractmethod
    def step_limit(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantStepLimit:
        raise NotImplementedError

    def contact_velocity(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array,
        args: Any,
        /,
    ) -> PyTree[Array]:
        del committed_history, time, args
        return jax.tree.map(
            lambda current, accepted: (current - accepted) / step_size,
            state,
            accepted_state,
        )

    def contact_velocity_scale(self, step_size: Array, /) -> Array | None:
        return jnp.ones_like(step_size) / step_size


@final
class FunctionalImplicitContactParticipant(AbstractImplicitContactParticipant):
    space: AbstractVectorSpace
    residual_action: Callable[..., ContactParticipantEvaluation]
    residual_jvp_action: Callable[..., PyTree[Array]]
    step_limit_action: Callable[..., ContactParticipantStepLimit]
    potential_action: Callable[..., Array] | None
    potential_hvp_action: Callable[..., PyTree[Array]] | None
    velocity_action: Callable[..., PyTree[Array]] | None
    velocity_scale_action: Callable[[Array], Array | None] | None
    _participant_id: str = eqx.field(static=True)

    @property
    def dof_space(self) -> AbstractVectorSpace:
        return self.space

    @property
    def participant_id(self) -> str:
        return self._participant_id

    @property
    def has_potential(self) -> bool:
        return self.potential_action is not None

    def evaluate(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantEvaluation:
        return self.residual_action(
            self.space.validate(state),
            committed_history,
            self.space.validate(accepted_state),
            time,
            step_size,
            args,
        )

    def residual_jvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> PyTree[Array]:
        return self.residual_jvp_action(
            self.space.validate(state),
            self.space.validate(direction),
            committed_history,
            self.space.validate(accepted_state),
            time,
            step_size,
            args,
        )

    def potential(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array | None:
        if self.potential_action is None:
            return None
        return self.potential_action(
            state, committed_history, accepted_state, time, step_size, args
        )

    def potential_hvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> PyTree[Array] | None:
        if self.potential_hvp_action is None:
            return None
        return self.potential_hvp_action(
            state, direction, committed_history, accepted_state, time, step_size, args
        )

    def step_limit(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantStepLimit:
        return self.step_limit_action(
            state, direction, accepted_state, time, step_size, args
        )

    def contact_velocity(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array,
        args: Any,
        /,
    ) -> PyTree[Array]:
        if self.velocity_action is None:
            return super().contact_velocity(
                state, committed_history, accepted_state, time, step_size, args
            )
        return self.velocity_action(
            state, committed_history, accepted_state, time, step_size, args
        )

    def contact_velocity_scale(self, step_size: Array, /) -> Array | None:
        if self.velocity_scale_action is None:
            return super().contact_velocity_scale(step_size)
        return self.velocity_scale_action(step_size)


@checked
def make_implicit_contact_participant(
    dof_space: AbstractVectorSpace,
    residual_action: Callable[..., ContactParticipantEvaluation],
    residual_jvp_action: Callable[..., PyTree[Array]],
    step_limit_action: Callable[..., ContactParticipantStepLimit],
    /,
    *,
    participant_id: str,
    potential_action: Callable[..., Array] | None = None,
    potential_hvp_action: Callable[..., PyTree[Array]] | None = None,
    velocity_action: Callable[..., PyTree[Array]] | None = None,
    velocity_scale_action: Callable[[Array], Array | None] | None = None,
) -> FunctionalImplicitContactParticipant:
    if not participant_id:
        raise ValueError("participant_id must be nonempty.")
    if (potential_action is None) != (potential_hvp_action is None):
        raise ValueError("Potential and exact HVP actions must be supplied together.")
    if (velocity_action is None) != (velocity_scale_action is None):
        raise ValueError(
            "Velocity and derivative scale actions must be supplied together."
        )
    return FunctionalImplicitContactParticipant(
        dof_space,
        residual_action,
        residual_jvp_action,
        step_limit_action,
        potential_action,
        potential_hvp_action,
        velocity_action,
        velocity_scale_action,
        participant_id,
    )


@final
class _KinematicAction(StrictModule, NonTrainableState):
    geometry: AbstractContactParticipant
    state: PyTree[Array]

    def __call__(self, direction: PyTree[Array], /) -> Array:
        return self.geometry.velocities(self.state, direction)


@final
class _KinematicTranspose(StrictModule, NonTrainableState):
    geometry: AbstractContactParticipant
    state: PyTree[Array]

    def __call__(self, effort: Array, /) -> PyTree[Array]:
        return self.geometry.effort_pullback(self.state, effort)


@checked
def linearize_contact_kinematics(
    geometry: AbstractContactParticipant, state: PyTree[Array], /
) -> ContactKinematicLinearization:
    base = geometry.source_space.validate(state)
    tangent = FunctionLinearOperator(
        _KinematicAction(geometry, base),
        source=geometry.tangent_space,
        target=geometry.contact_velocity_space,
        transpose_action=_KinematicTranspose(geometry, base),
        operator_id=f"{geometry.participant_id}:kinematic-tangent",
    )
    return ContactKinematicLinearization(
        geometry.positions(base),
        tangent,
        geometry.participant_id,
        geometry.surface_plan.topology_id,
    )


@eqx.filter_custom_jvp
def participant_residual(
    participant: AbstractImplicitContactParticipant,
    state: PyTree[Array],
    committed_history: PyTree[Array],
    accepted_state: PyTree[Array],
    time: Array,
    step_size: Array | None,
    args: Any,
    /,
) -> PyTree[Array]:
    """Physical residual with the participant's authoritative state tangent."""
    return participant.evaluate(
        state, committed_history, accepted_state, time, step_size, args
    ).residual


@participant_residual.def_jvp
def _participant_residual_jvp(
    primals: tuple[
        AbstractImplicitContactParticipant,
        PyTree[Array],
        PyTree[Array],
        PyTree[Array],
        Array,
        Array | None,
        Any,
    ],
    tangents: tuple[Any, ...],
) -> tuple[PyTree[Array], PyTree[Array]]:
    participant, state, history, accepted, time, step_size, args = primals
    owner_dot, state_dot, history_dot, accepted_dot, time_dot, step_dot, args_dot = (
        tangents
    )
    context = (participant, history, accepted, time, step_size, args)
    context_dot = (owner_dot, history_dot, accepted_dot, time_dot, step_dot, args_dot)

    def context_residual(
        values: tuple[
            AbstractImplicitContactParticipant,
            PyTree[Array],
            PyTree[Array],
            Array,
            Array | None,
            Any,
        ],
        /,
    ) -> PyTree[Array]:
        owner, old, base, clock, dt, arguments = values
        return owner.evaluate(state, old, base, clock, dt, arguments).residual

    residual, context_action = eqx.filter_jvp(
        context_residual, (context,), (context_dot,)
    )
    direction = jax.tree.map(
        lambda value, tangent: jnp.zeros_like(value) if tangent is None else tangent,
        state,
        state_dot,
        is_leaf=lambda value: value is None,
    )
    action = participant.residual_jvp(
        state, direction, history, accepted, time, step_size, args
    )
    derivative = jax.tree.map(
        lambda physical, extra: physical if extra is None else physical + extra,
        action,
        context_action,
        is_leaf=lambda value: value is None,
    )
    return residual, derivative


def axisymmetric_radial_metric_weights(
    positions: ArrayLike, base_volumes: ArrayLike, /
) -> Array:
    """Compute physical axisymmetric ring volumes ``2 * pi * r * V_base``."""
    coords = jnp.asarray(positions)
    volumes = jnp.asarray(base_volumes, dtype=coords.dtype)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("Axisymmetric positions must have shape (N, 2) as (r, z).")
    if volumes.shape != (coords.shape[0],):
        raise ValueError("base_volumes must match the leading particle count.")
    radii = coords[:, 0]
    return (2.0 * jnp.pi) * radii * volumes


def f_bar_deformation_gradient(
    deformation_gradient: ArrayLike,
    cell_indices: ArrayLike,
    weights: ArrayLike,
    /,
    *,
    cell_count: int,
    blend: float = 1.0,
) -> tuple[Array, Array, Array]:
    """F-bar volumetric locking alleviation ``F_bar = (J_bar / J)^(1/d) F``.

    For 3x3 deformation gradients (3-D Cartesian or axisymmetric ``(r, z, theta)``),
    uses the exact ``1/3`` volumetric exponent so ``det(F_bar) == J_eff`` identically.
    For 2x2 plane-strain deformation gradients, uses ``1/2`` so ``det(F_bar) == J_eff``
    while keeping ``F_33 == 1`` outside the in-plane block.
    Returns ``(F_bar, J_local, J_bar_per_particle)``.
    """
    f_arr = jnp.asarray(deformation_gradient)
    cells = jnp.asarray(cell_indices, dtype=jnp.int32)
    w_arr = jnp.asarray(weights, dtype=f_arr.dtype)
    if (
        f_arr.ndim != 3
        or f_arr.shape[1] != f_arr.shape[2]
        or f_arr.shape[1] not in (2, 3)
    ):
        raise ValueError("deformation_gradient must have shape (P, 2, 2) or (P, 3, 3).")
    count = f_arr.shape[0]
    if cells.shape != (count,) or w_arr.shape != (count,):
        raise ValueError("cell_indices and weights must have shape (P,).")
    if isinstance(cell_count, bool) or not isinstance(cell_count, (int, np.integer)):
        raise TypeError("cell_count must be an explicit static integer.")
    n_cells = int(cell_count)
    if n_cells < 1:
        raise ValueError("cell_count must be positive.")
    blend_f = float(blend)
    if not np.isfinite(blend_f) or not (0.0 <= blend_f <= 1.0):
        raise ValueError("blend must be finite and lie in [0, 1].")
    dim = f_arr.shape[1]
    det_f = determinant_small_linear(SmallLinearSolvePlan(dim), f_arr)
    w_sum = jnp.zeros((n_cells,), dtype=f_arr.dtype).at[cells].add(w_arr)
    wj_sum = jnp.zeros((n_cells,), dtype=f_arr.dtype).at[cells].add(w_arr * det_f)
    safe_w = jnp.where(w_sum > 0.0, w_sum, jnp.ones_like(w_sum))
    j_bar_cell = wj_sum / safe_w
    j_bar = j_bar_cell[cells]
    alpha = jnp.asarray(blend_f, dtype=f_arr.dtype)
    j_eff = alpha * j_bar + (1.0 - alpha) * det_f
    tiny = jnp.finfo(f_arr.dtype).tiny
    safe_det = jnp.maximum(det_f, tiny)
    safe_eff = jnp.maximum(j_eff, tiny)
    inv_dim = jnp.asarray(1.0 / dim, dtype=f_arr.dtype)
    scale = (safe_eff / safe_det) ** inv_dim
    f_bar = f_arr * scale[:, None, None]
    return f_bar, det_f, j_bar


@final
class AxisymmetricFBarMPMHistory(StrictModule, NonTrainableState):
    """Committed grid velocity and 3x3 particle deformation state for implicit MPM."""

    grid_velocity: Array
    deformation_gradient: Array

    def __init__(
        self, grid_velocity: ArrayLike, deformation_gradient: ArrayLike, /
    ) -> None:
        vel = jnp.asarray(grid_velocity, dtype=jnp.float64)
        def_grad = jnp.asarray(deformation_gradient, dtype=jnp.float64)
        if vel.ndim != 2 or vel.shape[1] not in (2, 3):
            raise ValueError("grid_velocity must have shape (G, d) with d in (2, 3).")
        if def_grad.ndim != 3 or def_grad.shape[1:] != (3, 3):
            raise ValueError("deformation_gradient must have shape (P, 3, 3).")
        self.grid_velocity = vel
        self.deformation_gradient = def_grad


@final
class _MPMGridToParticleAction(StrictModule, NonTrainableState):
    node_indices: Array
    weights: Array

    def __call__(self, grid_values: Array, /) -> Array:
        gathered = grid_values[self.node_indices]
        return contract("ps,psd->pd", self.weights.astype(grid_values.dtype), gathered)


@final
class _MPMGridToParticleTranspose(StrictModule, NonTrainableState):
    node_indices: Array
    weights: Array
    grid_shape: tuple[int, int] = eqx.field(static=True)

    def __call__(self, particle_effort: Array, /) -> Array:
        contribs = (
            self.weights.astype(particle_effort.dtype)[..., None]
            * particle_effort[:, None, :]
        )
        return (
            jnp.zeros(self.grid_shape, dtype=particle_effort.dtype)
            .at[self.node_indices]
            .add(contribs)
        )


def _uniform_2d_bilinear_transfer(
    origin: tuple[float, float],
    spacing: tuple[float, float],
    cells: tuple[int, int],
    particles: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear 2-D structured grid nodes, cell IDs, weights, and gradients."""
    ox, oy = origin
    hx, hy = spacing
    nx, ny = cells
    xs = ox + hx * np.arange(nx + 1, dtype=np.float64)
    ys = oy + hy * np.arange(ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.stack((gx.reshape((-1,)), gy.reshape((-1,))), axis=-1)

    p_count = particles.shape[0]
    node_idx = np.zeros((p_count, 4), dtype=np.int32)
    weights = np.zeros((p_count, 4), dtype=np.float64)
    grads = np.zeros((p_count, 4, 2), dtype=np.float64)
    cell_ids = np.zeros((p_count,), dtype=np.int32)
    stride = ny + 1
    for p in range(p_count):
        fx = (particles[p, 0] - ox) / hx
        fy = (particles[p, 1] - oy) / hy
        ix = int(np.clip(np.floor(fx), 0, nx - 1))
        iy = int(np.clip(np.floor(fy), 0, ny - 1))
        xi = fx - ix
        eta = fy - iy
        if not (-1.0e-12 <= xi <= 1.0 + 1.0e-12 and -1.0e-12 <= eta <= 1.0 + 1.0e-12):
            raise ValueError("Particle lies outside the uniform 2-D grid bounds.")
        xi = float(np.clip(xi, 0.0, 1.0))
        eta = float(np.clip(eta, 0.0, 1.0))
        cell_ids[p] = ix * ny + iy
        n00 = ix * stride + iy
        n10 = (ix + 1) * stride + iy
        n01 = ix * stride + (iy + 1)
        n11 = (ix + 1) * stride + (iy + 1)
        node_idx[p] = (n00, n10, n01, n11)
        weights[p] = (
            (1.0 - xi) * (1.0 - eta),
            xi * (1.0 - eta),
            (1.0 - xi) * eta,
            xi * eta,
        )
        grads[p, 0] = (-(1.0 - eta) / hx, -(1.0 - xi) / hy)
        grads[p, 1] = ((1.0 - eta) / hx, -xi / hy)
        grads[p, 2] = (-eta / hx, (1.0 - xi) / hy)
        grads[p, 3] = (eta / hx, xi / hy)
    return nodes, cell_ids, node_idx, weights, grads


def _validate_mpm_geometry(
    node_positions: ArrayLike,
    particle_positions: ArrayLike,
    particle_volumes: ArrayLike,
    particle_cell_indices: ArrayLike,
    transfer_node_indices: ArrayLike,
    transfer_weights: ArrayLike,
    transfer_gradients: ArrayLike,
    coord: MPMContactCoordinateSystem,
    cell_count: int | None,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    nodes = np.asarray(node_positions, dtype=np.float64)
    pts = np.asarray(particle_positions, dtype=np.float64)
    base_vol = np.asarray(particle_volumes, dtype=np.float64)
    cells = np.asarray(particle_cell_indices, dtype=np.int32)
    t_idx = np.asarray(transfer_node_indices, dtype=np.int32)
    t_w = np.asarray(transfer_weights, dtype=np.float64)
    t_g = np.asarray(transfer_gradients, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] not in (2, 3) or nodes.shape[0] == 0:
        raise ValueError("node_positions must have shape (G, d) with d in (2, 3).")
    g_count, dim = nodes.shape
    if coord == "axisymmetric" and dim != 2:
        raise ValueError("Axisymmetric MPM contact requires 2-D (r, z) coordinates.")
    if pts.ndim != 2 or pts.shape[1] != dim or pts.shape[0] == 0:
        raise ValueError("particle_positions must have shape (P, d).")
    p_count = pts.shape[0]
    if (
        base_vol.shape != (p_count,)
        or np.any(~np.isfinite(base_vol))
        or np.any(base_vol <= 0.0)
    ):
        raise ValueError("particle_volumes must be finite and positive with shape (P,).")
    if cells.shape != (p_count,) or np.any(cells < 0):
        raise ValueError("particle_cell_indices must be nonnegative int32 (P,).")
    n_cells = int(np.max(cells) + 1) if cell_count is None else int(cell_count)
    if n_cells <= int(np.max(cells)):
        raise ValueError("cell_count must exceed every particle cell index.")
    if (
        t_idx.ndim != 2
        or t_idx.shape[0] != p_count
        or t_w.shape != t_idx.shape
        or t_g.shape != (p_count, t_idx.shape[1], dim)
        or np.any(t_idx < 0)
        or np.any(t_idx >= g_count)
        or any(np.any(~np.isfinite(a)) for a in (nodes, pts, t_w, t_g))
        or np.any(np.abs(t_w.sum(axis=-1) - 1.0) > 1.0e-10)
    ):
        raise ValueError("MPM transfer indices, weights, and gradients are invalid.")
    return nodes, pts, base_vol, cells, t_idx, t_w, t_g, n_cells


def _validate_mpm_material_and_bc(
    nodes: np.ndarray,
    pts: np.ndarray,
    base_vol: np.ndarray,
    coord: MPMContactCoordinateSystem,
    density: ArrayLike,
    shear_modulus: ArrayLike,
    lame_lambda: ArrayLike,
    f_bar_blend: float,
    dirichlet_penalty: float,
    fixed_node_mask: ArrayLike | None,
    gravity: ArrayLike | None,
    /,
) -> tuple[np.ndarray, float, float, float, float, float, np.ndarray, np.ndarray]:
    g_count, dim = nodes.shape
    rho_v = float(np.asarray(density, dtype=np.float64))
    mu_v = float(np.asarray(shear_modulus, dtype=np.float64))
    lam_v = float(np.asarray(lame_lambda, dtype=np.float64))
    blend_v = float(f_bar_blend)
    pen_v = float(dirichlet_penalty)
    if (
        any(not np.isfinite(v) or v <= 0.0 for v in (rho_v, mu_v, pen_v))
        or not np.isfinite(lam_v)
        or lam_v < 0.0
        or not np.isfinite(blend_v)
        or not (0.0 <= blend_v <= 1.0)
    ):
        raise ValueError("Invalid MPM material or F-bar stabilization parameters.")
    match coord:
        case "cartesian":
            phys_vol = base_vol.copy()
        case "axisymmetric":
            if np.any(pts[:, 0] <= 0.0):
                raise ValueError(
                    "Axisymmetric MPM particles must have strictly positive radius r > 0."
                )
            phys_vol = 2.0 * np.pi * pts[:, 0] * base_vol
        case unreachable:
            assert_never(unreachable)
    grav = (
        np.zeros((dim,), dtype=np.float64)
        if gravity is None
        else np.asarray(gravity, dtype=np.float64)
    )
    if grav.shape != (dim,) or np.any(~np.isfinite(grav)):
        raise ValueError(f"gravity must be finite with shape {(dim,)}.")
    if fixed_node_mask is None:
        fixed_mask = np.zeros((g_count, dim), dtype=np.bool_)
    else:
        raw_m = np.asarray(fixed_node_mask, dtype=np.bool_)
        if raw_m.shape == (g_count,):
            fixed_mask = np.broadcast_to(raw_m[:, None], (g_count, dim)).copy()
        elif raw_m.shape == (g_count, dim):
            fixed_mask = raw_m.copy()
        else:
            raise ValueError("fixed_node_mask must have shape (G,) or (G, d).")
    if coord == "axisymmetric":
        fixed_mask[nodes[:, 0] <= 1.0e-12, 0] = True
    return phys_vol, rho_v, mu_v, lam_v, blend_v, pen_v, fixed_mask, grav


@final
class AxisymmetricFBarMPMContactPlan(StrictModule, NonTrainableState):
    """Implicit Neo-Hookean MPM plan with optional axisymmetric metric and F-bar."""

    __strict_contract__ = True

    node_positions: Array
    particle_positions: Array
    base_particle_volumes: Array
    physical_particle_volumes: Array
    particle_cell_indices: Array
    transfer_node_indices: Array
    transfer_weights: Array
    transfer_gradients: Array
    density: Array
    shear_modulus: Array
    lame_lambda: Array
    fixed_node_mask: Array
    gravity: Array
    nodal_mass: Array
    coordinate_system: MPMContactCoordinateSystem = eqx.field(static=True)
    volumetric_mode: MPMContactVolumetricMode = eqx.field(static=True)
    f_bar_blend: float = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    spatial_dimension: int = eqx.field(static=True)
    dirichlet_penalty: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        node_positions: ArrayLike,
        particle_positions: ArrayLike,
        particle_volumes: ArrayLike,
        particle_cell_indices: ArrayLike,
        transfer_node_indices: ArrayLike,
        transfer_weights: ArrayLike,
        transfer_gradients: ArrayLike,
        /,
        *,
        density: ArrayLike = 1000.0,
        shear_modulus: ArrayLike = 1.0e4,
        lame_lambda: ArrayLike = 1.0e4,
        coordinate_system: MPMContactCoordinateSystem = "cartesian",
        volumetric_mode: MPMContactVolumetricMode = "standard",
        f_bar_blend: float = 1.0,
        cell_count: int | None = None,
        fixed_node_mask: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        dirichlet_penalty: float = 1.0e8,
        plan_id: str | None = None,
    ) -> None:
        coord = parse(coordinate_system, MPMContactCoordinateSystem, "coordinate_system")
        vol_mode = parse(volumetric_mode, MPMContactVolumetricMode, "volumetric_mode")
        nodes, pts, base_vol, cells, t_idx, t_w, t_g, n_cells = _validate_mpm_geometry(
            node_positions,
            particle_positions,
            particle_volumes,
            particle_cell_indices,
            transfer_node_indices,
            transfer_weights,
            transfer_gradients,
            coord,
            cell_count,
        )
        phys_vol, rho_v, mu_v, lam_v, blend_v, pen_v, fixed_mask, grav = (
            _validate_mpm_material_and_bc(
                nodes,
                pts,
                base_vol,
                coord,
                density,
                shear_modulus,
                lame_lambda,
                f_bar_blend,
                dirichlet_penalty,
                fixed_node_mask,
                gravity,
            )
        )
        g_count, dim = nodes.shape
        nodal_mass = np.zeros((g_count,), dtype=np.float64)
        np.add.at(nodal_mass, t_idx, (rho_v * phys_vol)[:, None] * t_w)
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "axisymmetric-fbar-mpm-contact-plan",
                    "coordinate_system": coord,
                    "volumetric_mode": vol_mode,
                    "f_bar_blend": float(blend_v).hex(),
                    "nodes": array_tree_fingerprint(nodes),
                    "particles": array_tree_fingerprint(pts),
                    "volumes": array_tree_fingerprint(phys_vol),
                    "cells": array_tree_fingerprint(cells),
                    "density": float(rho_v).hex(),
                    "shear": float(mu_v).hex(),
                    "lambda": float(lam_v).hex(),
                    "fixed": array_tree_fingerprint(fixed_mask),
                }
            )
            if plan_id is None
            else str(plan_id)
        )
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.node_positions = jnp.asarray(nodes, dtype=jnp.float64)
        self.particle_positions = jnp.asarray(pts, dtype=jnp.float64)
        self.base_particle_volumes = jnp.asarray(base_vol, dtype=jnp.float64)
        self.physical_particle_volumes = jnp.asarray(phys_vol, dtype=jnp.float64)
        self.particle_cell_indices = jnp.asarray(cells, dtype=jnp.int32)
        self.transfer_node_indices = jnp.asarray(t_idx, dtype=jnp.int32)
        self.transfer_weights = jnp.asarray(t_w, dtype=jnp.float64)
        self.transfer_gradients = jnp.asarray(t_g, dtype=jnp.float64)
        self.density = jnp.asarray(rho_v, dtype=jnp.float64)
        self.shear_modulus = jnp.asarray(mu_v, dtype=jnp.float64)
        self.lame_lambda = jnp.asarray(lam_v, dtype=jnp.float64)
        self.fixed_node_mask = jnp.asarray(fixed_mask, dtype=jnp.bool_)
        self.gravity = jnp.asarray(grav, dtype=jnp.float64)
        self.nodal_mass = jnp.asarray(nodal_mass, dtype=jnp.float64)
        self.coordinate_system = coord
        self.volumetric_mode = vol_mode
        self.f_bar_blend = blend_v
        self.cell_count = n_cells
        self.spatial_dimension = dim
        self.dirichlet_penalty = pen_v
        self.plan_id = identifier

    @classmethod
    def from_uniform_2d_grid(
        cls,
        origin: tuple[float, float],
        spacing: tuple[float, float],
        cells: tuple[int, int],
        particle_positions: ArrayLike,
        particle_volumes: ArrayLike,
        /,
        *,
        density: ArrayLike = 1000.0,
        shear_modulus: ArrayLike = 1.0e4,
        lame_lambda: ArrayLike = 1.0e4,
        coordinate_system: MPMContactCoordinateSystem = "cartesian",
        volumetric_mode: MPMContactVolumetricMode = "standard",
        f_bar_blend: float = 1.0,
        fixed_node_mask: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        dirichlet_penalty: float = 1.0e8,
        plan_id: str | None = None,
    ) -> AxisymmetricFBarMPMContactPlan:
        pts = np.asarray(particle_positions, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("particle_positions must have shape (P, 2).")
        nodes, cell_ids, node_idx, weights, grads = _uniform_2d_bilinear_transfer(
            origin, spacing, cells, pts
        )
        return cls(
            nodes,
            pts,
            particle_volumes,
            cell_ids,
            node_idx,
            weights,
            grads,
            density=density,
            shear_modulus=shear_modulus,
            lame_lambda=lame_lambda,
            coordinate_system=coordinate_system,
            volumetric_mode=volumetric_mode,
            f_bar_blend=f_bar_blend,
            cell_count=cells[0] * cells[1],
            fixed_node_mask=fixed_node_mask,
            gravity=gravity,
            dirichlet_penalty=dirichlet_penalty,
            plan_id=plan_id,
        )

    def prepare(
        self, /, *, participant_id: str | None = None
    ) -> AxisymmetricFBarMPMContactParticipant:
        return prepare_axisymmetric_fbar_mpm_contact_participant(
            self, participant_id=participant_id
        )


def _embed_2x2_to_3x3(f_2x2: Array, f_33: Array, /) -> Array:
    """Embed (P, 2, 2) in-plane deformation gradient with (P,) out-of-plane stretch."""
    dtype = f_2x2.dtype
    count = f_2x2.shape[0]
    zeros_col = jnp.zeros((count, 2, 1), dtype=dtype)
    top = jnp.concatenate((f_2x2, zeros_col), axis=-1)
    bot_zero = jnp.zeros((count, 1, 2), dtype=dtype)
    bot = jnp.concatenate((bot_zero, f_33[:, None, None]), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def _bernstein_cubic_step_limit(
    f_0: Array,
    df_ray: Array,
    r_a: Array,
    r_b: Array,
    /,
    *,
    margin: float = 1.0e-8,
    iterations: int = 32,
) -> tuple[Array, Array]:
    """Conservatively bound max t in [0, 1] with det(F_0 + s dF) > margin & r(s) > margin on [0, t]."""
    dtype = f_0.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    eps = jnp.asarray(margin, dtype=dtype)
    third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    two_thirds = jnp.asarray(2.0 / 3.0, dtype=dtype)

    plan3 = SmallLinearSolvePlan(3)
    c0 = determinant_small_linear(plan3, f_0)
    c3 = determinant_small_linear(plan3, df_ray)
    p_plus = determinant_small_linear(plan3, f_0 + df_ray)
    p_minus = determinant_small_linear(plan3, f_0 - df_ray)
    c2 = 0.5 * (p_plus + p_minus) - c0
    c1 = 0.5 * (p_plus - p_minus) - c3
    start_ok = jnp.all(c0 > eps) & jnp.all(r_a > eps)

    def interval_safe(a: Array, b: Array) -> Array:
        h = b - a
        q0 = c0 + a * (c1 + a * (c2 + a * c3))
        q1 = h * (c1 + a * (2.0 * c2 + 3.0 * a * c3))
        q2 = (h * h) * (c2 + 3.0 * a * c3)
        q3 = (h * h * h) * c3
        b0 = q0
        b1 = q0 + third * q1
        b2 = q0 + two_thirds * q1 + third * q2
        b3 = q0 + q1 + q2 + q3
        min_bern = jnp.minimum(jnp.minimum(b0, b1), jnp.minimum(b2, b3))
        rad_a = r_a + a * r_b
        rad_b = r_a + b * r_b
        return jnp.all(min_bern > eps) & jnp.all(rad_a > eps) & jnp.all(rad_b > eps)

    def march_body(_: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        t_safe, width = carry
        cand = jnp.minimum(t_safe + width, one)
        ok = interval_safe(t_safe, cand)
        next_t = jnp.where(ok, cand, t_safe)
        next_w = jnp.where(ok, jnp.minimum(2.0 * width, one - next_t), 0.5 * width)
        return next_t, next_w

    t_safe, _ = jax.lax.fori_loop(0, iterations, march_body, (zero, one))
    return jnp.where(start_ok, t_safe, zero), start_ok


@final
class AxisymmetricFBarMPMContactParticipant(AbstractImplicitContactParticipant):
    """Implicit Total-Lagrangian MPM contact participant supporting Cartesian, Axisymmetric, and F-bar."""

    plan: AxisymmetricFBarMPMContactPlan
    space: ArraySpace
    particle_displacement_operator: FunctionLinearOperator
    _participant_id: str = eqx.field(static=True)

    @property
    def dof_space(self) -> ArraySpace:
        return self.space

    @property
    def participant_id(self) -> str:
        return self._participant_id

    @property
    def has_potential(self) -> bool:
        return True

    def _history(self, history: PyTree[Array], /) -> AxisymmetricFBarMPMHistory:
        if not isinstance(history, AxisymmetricFBarMPMHistory):
            raise TypeError("Requires AxisymmetricFBarMPMHistory.")
        self.space.validate(history.grid_velocity)
        return history

    def _raw_kinematics(self, displacement: Array, /) -> tuple[Array, Array, Array]:
        """Compute Total-Lagrangian in-plane F_local, embedded 3x3 F_raw, and radial ratio."""
        dtype = displacement.dtype
        dim = self.plan.spatial_dimension
        u_gathered = displacement[self.plan.transfer_node_indices]
        grad_u = contract(
            "psi,psj->pij",
            u_gathered,
            self.plan.transfer_gradients.astype(dtype),
        )
        eye_d = jnp.eye(dim, dtype=dtype)[None, :, :]
        f_local = eye_d + grad_u
        count = f_local.shape[0]
        match self.plan.coordinate_system:
            case "cartesian":
                radial_ratio = jnp.ones((count,), dtype=dtype)
                f_raw = f_local if dim == 3 else _embed_2x2_to_3x3(f_local, radial_ratio)
            case "axisymmetric":
                u_particle = self.particle_displacement_operator.mv(displacement)
                r0 = self.plan.particle_positions[:, 0].astype(dtype)
                radial_ratio = (r0 + u_particle[:, 0]) / r0
                f_raw = _embed_2x2_to_3x3(f_local, radial_ratio)
            case unreachable:
                assert_never(unreachable)
        return f_local, f_raw, radial_ratio

    def _deformation_gradients(
        self, displacement: Array, /
    ) -> tuple[Array, Array, Array]:
        dtype = displacement.dtype
        dim = self.plan.spatial_dimension
        f_local, f_raw, radial_ratio = self._raw_kinematics(displacement)
        match self.plan.volumetric_mode:
            case "standard":
                f_eff = f_raw
            case "f-bar":
                volumes = self.plan.physical_particle_volumes.astype(dtype)
                if self.plan.coordinate_system == "cartesian" and dim == 2:
                    # Preserve 2-D plane strain (F_33 == 1) by applying 2x2 F-bar in-plane first.
                    f_eff_2d, _, _ = f_bar_deformation_gradient(
                        f_local,
                        self.plan.particle_cell_indices,
                        volumes,
                        cell_count=self.plan.cell_count,
                        blend=self.plan.f_bar_blend,
                    )
                    f_eff = _embed_2x2_to_3x3(f_eff_2d, radial_ratio)
                else:
                    f_eff, _, _ = f_bar_deformation_gradient(
                        f_raw,
                        self.plan.particle_cell_indices,
                        volumes,
                        cell_count=self.plan.cell_count,
                        blend=self.plan.f_bar_blend,
                    )
            case unreachable:
                assert_never(unreachable)
        return f_raw, f_eff, radial_ratio

    def potential(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        del time
        disp = self.space.validate(state)
        dtype = disp.dtype
        history = self._history(committed_history)
        _, f_eff, _ = self._deformation_gradients(disp)
        det_eff = determinant_small_linear(SmallLinearSolvePlan(3), f_eff)
        safe_j = jnp.maximum(det_eff, jnp.finfo(dtype).tiny)
        mu = self.plan.shear_modulus.astype(dtype)
        lam = self.plan.lame_lambda.astype(dtype)
        psi = (
            0.5 * mu * (jnp.sum(f_eff * f_eff, axis=(-2, -1)) - 3.0)
            - mu * jnp.log(safe_j)
            + 0.5 * lam * (det_eff - 1.0) ** 2
        )
        energy = jnp.sum(self.plan.physical_particle_volumes.astype(dtype) * psi)
        energy = energy - jnp.sum(
            self.plan.nodal_mass[:, None].astype(dtype)
            * self.plan.gravity[None, :].astype(dtype)
            * disp
        )
        if isinstance(args, Mapping) and "nodal_force" in args:
            energy = energy - jnp.sum(
                jnp.asarray(args["nodal_force"], dtype=dtype) * disp
            )
        inactive_nodes = self.plan.nodal_mass <= 0.0
        pin_mask = self.plan.fixed_node_mask | inactive_nodes[:, None]
        energy = energy + 0.5 * jnp.asarray(
            self.plan.dirichlet_penalty, dtype=dtype
        ) * jnp.sum(jnp.where(pin_mask, disp * disp, 0.0))
        if step_size is not None:
            accepted = self.space.validate(accepted_state)
            predictor = accepted + step_size * history.grid_velocity
            delta = disp - predictor
            energy = energy + 0.5 * jnp.sum(
                self.plan.nodal_mass[:, None].astype(dtype) * delta * delta
            ) / (step_size * step_size)
        return energy

    def evaluate(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantEvaluation:
        disp = self.space.validate(state)
        history = self._history(committed_history)
        energy, residual = jax.value_and_grad(self.potential)(
            disp, history, accepted_state, time, step_size, args
        )
        f_raw, f_eff, radial_ratio = self._deformation_gradients(disp)
        det_raw = determinant_small_linear(SmallLinearSolvePlan(3), f_raw)
        det_eff = determinant_small_linear(SmallLinearSolvePlan(3), f_eff)
        min_j = jnp.minimum(jnp.min(det_raw), jnp.min(det_eff))
        finite = (
            jnp.isfinite(energy) & jnp.all(jnp.isfinite(residual)) & jnp.isfinite(min_j)
        )
        admissible = finite & (min_j > 0.0) & jnp.all(radial_ratio > 0.0)
        next_vel = (
            history.grid_velocity
            if step_size is None
            else (disp - self.space.validate(accepted_state)) / step_size
        )
        trial = AxisymmetricFBarMPMHistory(next_vel, f_eff)
        return ContactParticipantEvaluation(
            residual,
            trial,
            energy,
            admissible,
            admissible,
            admissible,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.zeros((), dtype=disp.dtype),
            jnp.asarray(jnp.inf, dtype=disp.dtype),
            jnp.where(admissible, jnp.int32(0), jnp.int32(1)),
            {
                "minimum_jacobian": min_j,
                "minimum_radial_ratio": jnp.min(radial_ratio),
            },
        )

    def residual_jvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        disp = self.space.validate(state)
        tangent = self.space.validate(direction)
        return jax.jvp(
            lambda q: jax.grad(self.potential)(
                q, committed_history, accepted_state, time, step_size, args
            ),
            (disp,),
            (tangent,),
        )[1]

    def potential_hvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        return self.residual_jvp(
            state, direction, committed_history, accepted_state, time, step_size, args
        )

    def step_limit(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantStepLimit:
        del accepted_state, time, step_size, args
        disp = self.space.validate(state)
        delta = self.space.validate(direction)
        dtype = disp.dtype
        _, f_0, r_a = self._raw_kinematics(disp)
        _, f_1, r_1 = self._raw_kinematics(disp + delta)
        step, start_ok = _bernstein_cubic_step_limit(f_0, f_1 - f_0, r_a, r_1 - r_a)
        finite = jnp.all(jnp.isfinite(disp)) & jnp.all(jnp.isfinite(delta))
        valid = finite & start_ok
        guarantee = ContactGuaranteeEvidence(
            ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE,
            finite=finite,
            work_complete=valid,
            failure_code=jnp.where(valid, jnp.int32(0), jnp.int32(1)),
            backend_id=self.plan.plan_id,
        )
        return ContactParticipantStepLimit(
            jnp.where(valid, step, jnp.zeros((), dtype=dtype)),
            valid,
            valid,
            guarantee,
            jnp.where(valid, jnp.int32(0), jnp.int32(1)),
            jnp.asarray(-1, dtype=jnp.int32),
            self.participant_id,
        )


@checked
def prepare_axisymmetric_fbar_mpm_contact_participant(
    plan: AxisymmetricFBarMPMContactPlan, /, *, participant_id: str | None = None
) -> AxisymmetricFBarMPMContactParticipant:
    """Prepare one AxisymmetricFBarMPMContactParticipant with exact particle transfer."""
    dtype = plan.node_positions.dtype
    g_shape = (plan.node_positions.shape[0], plan.spatial_dimension)
    p_shape = (plan.particle_positions.shape[0], plan.spatial_dimension)
    source = ArraySpace(g_shape, dtype=dtype)
    target = ArraySpace(p_shape, dtype=dtype)
    identifier = (
        f"{plan.plan_id}:mpm-mechanics" if participant_id is None else str(participant_id)
    )
    if not identifier:
        raise ValueError("participant_id must be nonempty.")
    operator = FunctionLinearOperator(
        _MPMGridToParticleAction(plan.transfer_node_indices, plan.transfer_weights),
        source=source,
        target=target,
        transpose_action=_MPMGridToParticleTranspose(
            plan.transfer_node_indices, plan.transfer_weights, g_shape
        ),
        operator_id=f"{identifier}:particle-map",
    )
    return AxisymmetricFBarMPMContactParticipant(plan, source, operator, identifier)


__all__ = [
    "AbstractImplicitContactParticipant",
    "AxisymmetricFBarMPMContactParticipant",
    "AxisymmetricFBarMPMContactPlan",
    "AxisymmetricFBarMPMHistory",
    "ContactKinematicLinearization",
    "ContactMeritMode",
    "ContactParticipantEvaluation",
    "ContactParticipantStepLimit",
    "FunctionalImplicitContactParticipant",
    "MPMContactCoordinateSystem",
    "MPMContactVolumetricMode",
    "axisymmetric_radial_metric_weights",
    "f_bar_deformation_gradient",
    "linearize_contact_kinematics",
    "make_implicit_contact_participant",
    "participant_residual",
    "prepare_axisymmetric_fbar_mpm_contact_participant",
]
