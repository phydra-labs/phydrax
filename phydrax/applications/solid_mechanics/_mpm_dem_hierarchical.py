#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""GPU-batched hierarchical MPM x DEM constitutive homogenization.

Every MPM material point owns one lane in a pure-JAX ``vmap``-batched 3-D
periodic DEM representative volume element (RVE), eliminating sub-cycle strain
overshoot, mutable regression state, and plane-strain out-of-plane stress loss:

- Exact integer substepping ``N_sub = ceil(dt_macro / dt_dem_target)`` with
  exact ``dt_sub = dt_macro / N_sub`` and exact linear cell-matrix interpolation
  guaranteeing ``H_final == F_macro @ H_0`` to machine precision.
- Explicit RVE CFL step limit ``dt_rve = f_lim * R_min / max(||L @ H||_F, eps)``
  propagated into ``MPMConstitutiveResponse.suggested_step``.
- Full 6-component symmetric Cauchy stress preservation (including out-of-plane
  ``sigma_zz`` under 2-D plane-strain macro MPM) and full 3x3 Kirchhoff / First
  Piola-Kirchhoff tensors ``P = J sigma F^{-T}``.
- Pure-functional tail-window denoising (``"none"``, ``"mean"``,
  ``"weighted-ols"``) over the final ``W`` RVE substeps.
- Fail-closed Hill-Mandel virtual-power residual certification
  ``|sigma : D - (1 / V) sum_c f_c . v_rel_c| / max(|sigma : D|, power_scale)``.
- Analytical Kruyt/Guo 6x6 Voigt micromechanical tangent converted to the
  4th-order First Piola-Kirchhoff algorithmic tangent ``dP / dF`` for implicit
  MPM preconditioning and linearization.
"""

from __future__ import annotations

from math import prod
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import PyTreeDef
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ...discretization._periodic_cell import PeriodicCell
from ...discretization.particle._dem import (
    CompliantDEMBodyProperties,
    DEMEnergyLedgerState,
    DEMResolvedLoad,
    DEMRuntimeState,
    PreparedCompliantDEMDynamics,
)
from ...discretization.particle._dem_batch import (
    DEMBatchExecutionMode,
    DEMBatchExecutionPlan,
)
from ...discretization.particle._dem_coarse_graining import (
    kruyt_voigt_tangent_stiffness,
    KruytTangentEvaluation,
)
from ...discretization.particle._dem_contact import (
    CundallStrackTangentialPlan,
    DEMContactBatch,
    DEMContactHistory,
    DEMContactResponse,
    MindlinTangentialContactPlan,
)
from ...discretization.particle._dem_contact_state import (
    DEMCohesionHistory,
    DEMContactEvaluationContext,
    DEMNormalHistory,
    DEMRotationalHistory,
    DEMTangentialHistory,
    remap_dem_contact_history,
)
from ...discretization.particle._dem_kernels import reduce_rigid_contact
from ...discretization.particle._dem_periodic import (
    DEMPeriodicCellControlPlan,
    DEMPeriodicCellState,
)
from ...discretization.particle._dem_smooth import SmoothCoulombTangentialPlan
from ...discretization.particle._neighborhood import PreparedDenseParticleNeighborhood
from ...discretization.particle._pair_state import match_particle_pair_keys
from ...discretization.particle._pairwise import particle_pair_geometry
from ...discretization.particle._rigid_body import (
    rigid_body_angular_acceleration,
    rigid_body_drift,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ...ein import contract
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...linalg import (
    determinant_small_linear,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...materials._fe2 import FE2Plan, FE2Result
from ...typing import checked, parse


TailWindowDenoiseKind: TypeAlias = Literal["none", "mean", "weighted-ols"]

_SOLVE3 = SmallLinearSolvePlan(3, maximum_condition=float(np.finfo(np.float64).max))


# ---------------------------------------------------------------------------
# Tensor, Voigt, and Contact-Stiffness Helpers
# ---------------------------------------------------------------------------


def _cell_determinant_3x3(vectors: Array, /) -> Array:
    return jnp.sum(vectors[0] * jnp.cross(vectors[1], vectors[2]))


def _tensor3_to_voigt6(tensor: Array, /) -> Array:
    """Symmetric 3x3 tensor to Voigt ``[xx, yy, zz, yz, xz, xy]``."""
    sym = 0.5 * (tensor + tensor.T)
    return jnp.stack((sym[0, 0], sym[1, 1], sym[2, 2], sym[1, 2], sym[0, 2], sym[0, 1]))


def _engineering_voigt6_to_strain_tensor3(voigt: Array, /) -> Array:
    """Engineering Voigt strain ``[exx, eyy, ezz, 2eyz, 2exz, 2exy]`` to 3x3 tensor."""
    half = jnp.asarray(0.5, dtype=voigt.dtype)
    return jnp.array(
        [
            [voigt[0], half * voigt[5], half * voigt[4]],
            [half * voigt[5], voigt[1], half * voigt[3]],
            [half * voigt[4], half * voigt[3], voigt[2]],
        ],
        dtype=voigt.dtype,
    )


def _embed_deformation_gradient_3d(deformation: Array, dimension: int, /) -> Array:
    if dimension == 3:
        return deformation
    return jnp.eye(3, dtype=deformation.dtype).at[:2, :2].set(deformation)


def _scalar_real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.shape != () or not bool(jnp.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    return array


def _pair_stiffness_parameter(
    parameter: Array,
    left_material: Array,
    right_material: Array,
    material_count: int,
    /,
) -> Array:
    if parameter.ndim == 0:
        return jnp.broadcast_to(parameter, left_material.shape)
    if parameter.shape != (material_count, material_count):
        raise ValueError("Contact stiffness table does not match material count.")
    return parameter[left_material, right_material]


def _validate_supported_tangential_law(dynamics: PreparedCompliantDEMDynamics, /) -> None:
    tangential = dynamics.method.contact.tangential
    if tangential is None:
        return
    if not isinstance(
        tangential,
        (
            CundallStrackTangentialPlan,
            MindlinTangentialContactPlan,
            SmoothCoulombTangentialPlan,
        ),
    ):
        raise TypeError(
            "HierarchicalMPMDEMConstitutivePlan supports None, Cundall-Strack, "
            "Mindlin, or Smooth-Coulomb tangential contact laws."
        )


def _extract_tangential_stiffness(
    dynamics: PreparedCompliantDEMDynamics,
    batch: DEMContactBatch,
    left_material: Array,
    right_material: Array,
    /,
) -> Array:
    tangential = dynamics.method.contact.tangential
    dtype = batch.overlap.dtype
    if tangential is None:
        return jnp.zeros_like(batch.overlap)
    if isinstance(tangential, (CundallStrackTangentialPlan, SmoothCoulombTangentialPlan)):
        return _pair_stiffness_parameter(
            tangential.stiffness,
            left_material,
            right_material,
            dynamics.materials.material_count,
        ).astype(dtype)
    if isinstance(tangential, MindlinTangentialContactPlan):
        shear = dynamics.materials.effective_shear_modulus(
            left_material, right_material
        ).astype(dtype)
        return (
            8.0
            * shear
            * jnp.sqrt(jnp.maximum(batch.effective_radius * batch.overlap, 0.0))
        )
    raise TypeError("Unsupported tangential contact plan for Kruyt stiffness extraction.")


def _cundall_damped_load(load: Array, velocity: Array, alpha: Array, /) -> Array:
    """Apply Cundall non-viscous local damping ``F - alpha * |F| * sign(v)``."""
    return load - alpha * jnp.abs(load) * jnp.sign(velocity)


def _angular_acceleration(
    dynamics: PreparedCompliantDEMDynamics,
    kinematics: RigidBodyKinematics,
    body_properties: CompliantDEMBodyProperties,
    torque: Array,
    /,
) -> Array:
    return rigid_body_angular_acceleration(
        dynamics.bodies,
        kinematics,
        torque,
        inertia_com=body_properties.inertia_com,
        inverse_inertia_com=body_properties.inverse_inertia_com,
    )


def _spin_vector_from_velocity_gradient(velocity_gradient: Array, /) -> Array:
    """Axial spin vector ``omega`` satisfying ``omega x v == W v`` for ``W = skew(L)``."""
    skew = 0.5 * (velocity_gradient - velocity_gradient.T)
    return jnp.stack((skew[2, 1], skew[0, 2], skew[1, 0]))


def _periodic_cell_certificate(
    cell: PeriodicCell,
    control: DEMPeriodicCellControlPlan,
    v_next: Array,
    dt_sub: Array,
    velocity_gradient: Array,
    max_interaction_radius: float,
    /,
) -> tuple[Array, Array]:
    """Validate next periodic cell determinant, conditioning, and unique-image margin."""
    dtype = v_next.dtype
    det_next = _cell_determinant_3x3(v_next)
    inv_next, inv_ok = cell.inverse_for_vectors_with_status(v_next)
    cond_bound = (
        jnp.sqrt(jnp.sum(v_next * v_next))
        * jnp.sqrt(jnp.sum(inv_next * inv_next))
        / jnp.asarray(3.0, dtype=dtype)
    )
    shifted = contract("si,ij->sj", cell.image_shifts.astype(dtype), v_next)
    nonzero_shift = jnp.any(cell.image_shifts != 0, axis=-1)
    shortest = jnp.min(
        jnp.where(
            nonzero_shift,
            jnp.sqrt(jnp.sum(shifted * shifted, axis=-1)),
            jnp.asarray(jnp.inf, dtype=dtype),
        )
    )
    unique_margin = jnp.asarray(0.5, dtype=dtype) * shortest - jnp.asarray(
        max_interaction_radius, dtype=dtype
    )
    increment_norm = jnp.max(jnp.abs(dt_sub * velocity_gradient))
    cell_ok = (
        inv_ok
        & jnp.all(jnp.isfinite(v_next))
        & jnp.isfinite(det_next)
        & (det_next > 0.0)
        & (cond_bound <= control.maximum_condition_number)
        & (unique_margin > 0.0)
        & (increment_norm <= control.maximum_strain_increment)
    )
    return cell_ok, inv_ok


# ---------------------------------------------------------------------------
# Public CFL, Tail-Window Denoising, and Hill-Mandel Certificate Kernels
# ---------------------------------------------------------------------------


def rve_cfl_step_limit(
    velocity_gradient: ArrayLike,
    cell_matrix: ArrayLike,
    minimum_radius: ArrayLike,
    /,
    *,
    displacement_limit_fraction: ArrayLike = 0.05,
    eps: ArrayLike = 1.0e-15,
) -> Array:
    """Compute the explicit RVE CFL step limit ``f_lim * R_min / max(||L @ H||_F, eps)``.

    Limits per-macro-step affine periodic boundary displacement to at most
    ``displacement_limit_fraction * minimum_radius``.
    """
    vel_grad = jnp.asarray(velocity_gradient)
    dtype = vel_grad.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.dtype(jnp.float64)
        vel_grad = vel_grad.astype(dtype)
    cell_mat = jnp.asarray(cell_matrix, dtype=dtype)
    r_min = jnp.asarray(minimum_radius, dtype=dtype)
    f_lim = jnp.asarray(displacement_limit_fraction, dtype=dtype)
    floor = jnp.asarray(eps, dtype=dtype)
    if (
        vel_grad.ndim < 2
        or vel_grad.shape[-2] != vel_grad.shape[-1]
        or vel_grad.shape[-1] not in (2, 3)
    ):
        raise ValueError("velocity_gradient must end in a 2x2 or 3x3 matrix.")
    if cell_mat.shape[-2:] != vel_grad.shape[-2:]:
        raise ValueError("cell_matrix must match velocity_gradient tensor shape.")
    lh = contract("...ij,...jk->...ik", vel_grad, cell_mat)
    lh_sq = jnp.sum(lh * lh, axis=(-2, -1))
    pos_lh = lh_sq > jnp.zeros_like(lh_sq)
    rate_norm = jnp.where(
        pos_lh,
        jnp.sqrt(jnp.where(pos_lh, lh_sq, jnp.ones_like(lh_sq))),
        jnp.zeros_like(lh_sq),
    )
    return (f_lim * r_min) / jnp.maximum(rate_norm, floor)


def denoise_stress_tail_window(
    stresses: ArrayLike,
    times: ArrayLike,
    /,
    *,
    denoise_kind: TailWindowDenoiseKind = "weighted-ols",
    valid_mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Array:
    """Pure-functional tail-window stress denoiser over the final ``W`` RVE substeps.

    Supports ``"none"`` (final sample), ``"mean"`` (masked arithmetic mean), and
    ``"weighted-ols"`` (weighted ordinary least squares evaluated at ``times[-1]``,
    suppressing high-frequency granular noise while recovering exact linear trends).
    """
    mode = parse(denoise_kind, TailWindowDenoiseKind, "denoise_kind")
    series = jnp.asarray(stresses)
    dtype = series.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.dtype(jnp.float64)
        series = series.astype(dtype)
    t_vals = jnp.asarray(times, dtype=dtype)
    if series.ndim < 1 or series.shape[0] < 1:
        raise ValueError("stresses must have a non-empty leading window axis.")
    window = series.shape[0]
    if t_vals.shape != (window,):
        raise ValueError("times must have shape (W,) matching stresses.")
    mask = (
        jnp.ones((window,), dtype=jnp.bool_)
        if valid_mask is None
        else jnp.asarray(valid_mask, dtype=jnp.bool_)
    )
    if mask.shape != (window,):
        raise ValueError("valid_mask must have shape (W,) matching stresses.")

    match mode:
        case "none":
            return series[-1]
        case "mean":
            mask_f = mask.astype(dtype)
            count = jnp.sum(mask_f)
            safe_count = jnp.where(count > 0.0, count, jnp.asarray(1.0, dtype=dtype))
            weighted_sum = contract("w,w...->...", mask_f, series)
            return jnp.where(count > 0.0, weighted_sum / safe_count, series[-1])
        case "weighted-ols":
            if weights is None:
                denom_w = jnp.asarray(max(window - 1, 1), dtype=dtype)
                base_w = (
                    jnp.asarray(1.0, dtype=dtype)
                    + jnp.arange(window, dtype=dtype) / denom_w
                )
            else:
                base_w = jnp.asarray(weights, dtype=dtype)
                if base_w.shape != (window,):
                    raise ValueError("weights must have shape (W,) matching stresses.")
            w_eff = jnp.where(
                mask, jnp.maximum(base_w, jnp.asarray(0.0, dtype=dtype)), 0.0
            )
            u = t_vals - t_vals[-1]
            s0 = jnp.sum(w_eff)
            s1 = jnp.sum(w_eff * u)
            s2 = jnp.sum(w_eff * u * u)
            det = s0 * s2 - s1 * s1
            y0 = contract("w,w...->...", w_eff, series)
            y1 = contract("w,w...->...", w_eff * u, series)
            safe_s0 = jnp.where(s0 > 0.0, s0, jnp.asarray(1.0, dtype=dtype))
            mean_val = jnp.where(s0 > 0.0, y0 / safe_s0, series[-1])
            valid_count = jnp.sum(mask.astype(jnp.int32))
            scale = jnp.maximum(s0 * s2, jnp.finfo(dtype).tiny)
            degenerate = (valid_count < 2) | (
                det <= jnp.asarray(1.0e-12, dtype=dtype) * scale
            )
            safe_det = jnp.where(degenerate, jnp.asarray(1.0, dtype=dtype), det)
            ols_val = (s2 * y0 - s1 * y1) / safe_det
            return jnp.where(degenerate, mean_val, ols_val)
        case _:
            assert_never(mode)


@final
class HillMandelCertificate(StrictModule):
    """Fail-closed Hill-Mandel macro-vs-micro virtual-power balance certificate."""

    macro_power: Array
    micro_power: Array
    power_residual: Array
    power_scale: Array
    tolerance: float = eqx.field(static=True)
    certified: Array


def certify_hill_mandel_power(
    cauchy_stress: ArrayLike,
    velocity_gradient: ArrayLike,
    contact_forces: ArrayLike,
    contact_relative_velocities: ArrayLike,
    volume: ArrayLike,
    /,
    *,
    contact_active: ArrayLike | None = None,
    power_scale: ArrayLike = 1.0,
    tolerance: float = 1.0e-2,
) -> HillMandelCertificate:
    """Compute and certify the Hill-Mandel virtual-power residual.

    Evaluates ``residual = |sigma : D - (1 / V) sum_c f_c . v_rel_c| / max(|sigma : D|, power_scale)``
    where ``sigma`` is the symmetric Cauchy stress, ``D = sym(L)`` is the macro
    rate of deformation, and ``v_rel_c`` is the closing contact relative velocity.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float, np.number)):
        raise TypeError("Hill-Mandel tolerance must be a finite static real scalar.")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("Hill-Mandel tolerance must be finite and nonnegative.")
    sigma = jnp.asarray(cauchy_stress)
    dtype = sigma.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.dtype(jnp.float64)
        sigma = sigma.astype(dtype)
    vel_grad = jnp.asarray(velocity_gradient, dtype=dtype)
    forces = jnp.asarray(contact_forces, dtype=dtype)
    rel_vel = jnp.asarray(contact_relative_velocities, dtype=dtype)
    vol = jnp.asarray(volume, dtype=dtype)
    scale_floor = jnp.asarray(power_scale, dtype=dtype)
    if (
        sigma.ndim != 2
        or sigma.shape[0] != sigma.shape[1]
        or sigma.shape[0] not in (2, 3)
    ):
        raise ValueError("cauchy_stress must be a 2x2 or 3x3 matrix.")
    dim = sigma.shape[0]
    if vel_grad.shape != (dim, dim):
        raise ValueError("velocity_gradient must match cauchy_stress shape.")
    if forces.ndim != 2 or forces.shape[1] != dim or rel_vel.shape != forces.shape:
        raise ValueError(
            "contact_forces and contact_relative_velocities must have shape (C, d)."
        )
    active = (
        jnp.ones((forces.shape[0],), dtype=jnp.bool_)
        if contact_active is None
        else jnp.asarray(contact_active, dtype=jnp.bool_)
    )
    if active.shape != (forces.shape[0],):
        raise ValueError("contact_active must match contact count.")

    sigma_sym = 0.5 * (sigma + sigma.T)
    rate_of_def = 0.5 * (vel_grad + vel_grad.T)
    macro_power = contract("ij,ij->", sigma_sym, rate_of_def)
    contact_power = jnp.sum(
        jnp.where(
            active, jnp.sum(forces * rel_vel, axis=-1), jnp.asarray(0.0, dtype=dtype)
        )
    )
    safe_vol = jnp.where(vol > 0.0, vol, jnp.asarray(1.0, dtype=dtype))
    micro_power = contact_power / safe_vol
    safe_floor = jnp.where(scale_floor > 0.0, scale_floor, jnp.asarray(1.0, dtype=dtype))
    denom = jnp.maximum(jnp.abs(macro_power), safe_floor)
    residual = jnp.abs(macro_power - micro_power) / denom
    certified = (
        jnp.isfinite(vol)
        & (vol > 0.0)
        & jnp.isfinite(scale_floor)
        & (scale_floor > 0.0)
        & jnp.isfinite(macro_power)
        & jnp.isfinite(micro_power)
        & jnp.isfinite(residual)
        & (residual <= tol)
    )
    return HillMandelCertificate(
        macro_power=macro_power,
        micro_power=micro_power,
        power_residual=residual,
        power_scale=denom,
        tolerance=tol,
        certified=certified,
    )


# ---------------------------------------------------------------------------
# Runtime Parameters & Unpacked State Containers
# ---------------------------------------------------------------------------


@final
class HierarchicalMPMDEMParameters(StrictModule, NonTrainableState):
    """Dynamic stepping, damping, CFL, and certification parameters for MPM x DEM."""

    dt_dem_target: Array
    local_damping: Array
    displacement_limit_fraction: Array
    hill_mandel_power_scale: Array
    minimum_wave_modulus: Array

    def __init__(
        self,
        dt_dem_target: ArrayLike,
        /,
        *,
        local_damping: ArrayLike = 0.2,
        displacement_limit_fraction: ArrayLike = 0.05,
        hill_mandel_power_scale: ArrayLike = 1.0,
        minimum_wave_modulus: ArrayLike = 1.0,
    ) -> None:
        dt_target = _scalar_real(dt_dem_target, "dt_dem_target")
        damping = _scalar_real(local_damping, "local_damping")
        disp_frac = _scalar_real(
            displacement_limit_fraction, "displacement_limit_fraction"
        )
        hm_scale = _scalar_real(hill_mandel_power_scale, "hill_mandel_power_scale")
        wave_floor = _scalar_real(minimum_wave_modulus, "minimum_wave_modulus")
        if bool(dt_target <= 0.0):
            raise ValueError("dt_dem_target must be strictly positive.")
        if bool(damping < 0.0) or bool(damping >= 1.0):
            raise ValueError("local_damping must lie in [0, 1).")
        if bool(disp_frac <= 0.0):
            raise ValueError("displacement_limit_fraction must be strictly positive.")
        if bool(hm_scale <= 0.0):
            raise ValueError("hill_mandel_power_scale must be strictly positive.")
        if bool(wave_floor < 0.0):
            raise ValueError("minimum_wave_modulus must be nonnegative.")
        self.dt_dem_target = dt_target
        self.local_damping = damping
        self.displacement_limit_fraction = disp_frac
        self.hill_mandel_power_scale = hm_scale
        self.minimum_wave_modulus = wave_floor


@final
class HierarchicalRVEUnpackedState(StrictModule):
    """Unpacked per-material-point periodic DEM RVE state and macro kinematics."""

    rve_state: DEMRuntimeState
    deformation_gradient: Array
    cauchy_stress_voigt: Array
    cell_matrix: Array


# ---------------------------------------------------------------------------
# Lossless Static-Layout RVE State Codec
# ---------------------------------------------------------------------------


@final
class _MutableRVESubtree(StrictModule):
    """Per-step mutable DEM leaves (excluding static dense pair_keys/valid)."""

    kinematics: RigidBodyKinematics
    active: Array
    normal: DEMNormalHistory
    tangential: DEMTangentialHistory
    rotational: DEMRotationalHistory
    cohesion: DEMCohesionHistory
    contact_load: RigidBodyLoad
    energy: DEMEnergyLedgerState
    cell_state: DEMPeriodicCellState


def _mutable_rve_subtree(state: DEMRuntimeState, /) -> _MutableRVESubtree:
    """Extract all per-step mutable DEM leaves (excluding static pair_keys/valid)."""
    history = state.particle_history
    cell_state = state.periodic_cell
    if cell_state is None:
        raise ValueError("Hierarchical RVE state requires a deforming periodic_cell.")
    return _MutableRVESubtree(
        kinematics=state.kinematics,
        active=history.active,
        normal=history.normal,
        tangential=history.tangential,
        rotational=history.rotational,
        cohesion=history.cohesion,
        contact_load=state.loads.particle_contact,
        energy=state.energy,
        cell_state=cell_state,
    )


def _rebuild_rve_state(
    template: DEMRuntimeState,
    mutable: _MutableRVESubtree,
    dtype: DTypeLike,
    /,
) -> DEMRuntimeState:
    zero_load = RigidBodyLoad(
        jnp.zeros_like(mutable.contact_load.force, dtype=dtype),
        jnp.zeros_like(mutable.contact_load.torque, dtype=dtype),
    )
    loads = DEMResolvedLoad(
        particle_contact=mutable.contact_load,
        boundaries=(),
        gravity=zero_load,
        external=zero_load,
        total=mutable.contact_load,
    )
    history = DEMContactHistory(
        pair_keys=template.particle_history.pair_keys,
        valid=template.particle_history.valid,
        active=mutable.active,
        normal=mutable.normal,
        tangential=mutable.tangential,
        rotational=mutable.rotational,
        cohesion=mutable.cohesion,
    )
    body_properties = jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
        template.body_properties,
    )
    return DEMRuntimeState(
        kinematics=mutable.kinematics,
        body_properties=body_properties,
        particle_history=history,
        boundary_histories=(),
        neighborhood_cache=None,
        loads=loads,
        energy=mutable.energy,
        periodic_cell=mutable.cell_state,
        liquid=None,
    )


def _build_packer_spec(
    template: DEMRuntimeState, /
) -> tuple[tuple[tuple[int, int, tuple[int, ...], str], ...], PyTreeDef, int]:
    """Compute static flat-vector layout for ``(F_prev, sigma_voigt, mutable_rve)``."""
    mutable = _mutable_rve_subtree(template)
    leaves, treedef = jax.tree_util.tree_flatten(mutable)
    specs: list[tuple[int, int, tuple[int, ...], str]] = []
    offset = 15  # 9 entries for F_prev (3x3) + 6 entries for sigma_voigt (6,)
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        size = int(arr.size)
        if arr.dtype == jnp.dtype(jnp.bool_):
            kind = "bool"
        elif jnp.issubdtype(arr.dtype, jnp.integer):
            kind = "int32"
        else:
            kind = "float"
        specs.append((offset, offset + size, tuple(arr.shape), kind))
        offset += size
    return tuple(specs), treedef, offset


def _pack_single_rve_state(
    rve_state: DEMRuntimeState,
    deformation_gradient_3d: Array,
    cauchy_stress_voigt: Array,
    dtype: DTypeLike,
    /,
) -> Array:
    target_dtype = jnp.dtype(dtype)
    mutable = _mutable_rve_subtree(rve_state)
    leaves, _ = jax.tree_util.tree_flatten(mutable)
    chunks: list[Array] = [
        deformation_gradient_3d.astype(target_dtype).reshape((9,)),
        cauchy_stress_voigt.astype(target_dtype).reshape((6,)),
    ]
    for leaf in leaves:
        chunks.append(jnp.asarray(leaf, dtype=target_dtype).reshape((-1,)))
    return jnp.concatenate(chunks, axis=0)


def _unpack_single_rve_state(
    flat: Array,
    template: DEMRuntimeState,
    specs: tuple[tuple[int, int, tuple[int, ...], str], ...],
    treedef: PyTreeDef,
    /,
) -> tuple[DEMRuntimeState, Array, Array]:
    dtype = flat.dtype
    f_prev = flat[0:9].reshape((3, 3))
    sigma_voigt = flat[9:15]
    unpacked_leaves: list[Array] = []
    for start, stop, shape, kind in specs:
        chunk = flat[start:stop].reshape(shape)
        if kind == "bool":
            unpacked_leaves.append(chunk > jnp.asarray(0.5, dtype=dtype))
        elif kind == "int32":
            unpacked_leaves.append(jnp.round(chunk).astype(jnp.int32))
        else:
            unpacked_leaves.append(chunk)
    mutable = jax.tree_util.tree_unflatten(treedef, unpacked_leaves)
    if not isinstance(mutable, _MutableRVESubtree):
        raise RuntimeError("Unpacked DEM RVE subtree has unexpected structure.")
    rve_state = _rebuild_rve_state(template, mutable, dtype)
    return rve_state, f_prev, sigma_voigt


# ---------------------------------------------------------------------------
# Single-Snapshot Periodic DEM Contact & Micromechanics Evaluator
# ---------------------------------------------------------------------------


def _compute_rve_bulk_stresses(
    pair_force: Array,
    branch: Array,
    contact_active: Array,
    kinematics: RigidBodyKinematics,
    properties: CompliantDEMBodyProperties,
    cell_vectors: Array,
    /,
    *,
    include_kinetic_stress: bool,
) -> tuple[Array, Array, Array]:
    """Compute symmetric Love-Weber contact stress and optional kinetic stress."""
    dtype = pair_force.dtype
    force_act = jnp.where(contact_active[:, None], pair_force, 0.0)
    branch_act = jnp.where(contact_active[:, None], branch, 0.0)
    volume = jnp.abs(_cell_determinant_3x3(cell_vectors))
    safe_volume = jnp.where(volume > 0.0, volume, jnp.asarray(1.0, dtype=dtype))
    contact_virial = -jnp.sum(contract("ci,cj->cij", force_act, branch_act), axis=0)
    contact_stress = contact_virial / safe_volume
    contact_stress_sym = 0.5 * (contact_stress + contact_stress.T)
    if not include_kinetic_stress:
        return contact_stress_sym, contact_stress_sym, volume
    masses = jnp.where(properties.active, properties.masses, 0.0)
    total_mass = jnp.sum(masses)
    mean_vel = jnp.sum(masses[:, None] * kinematics.velocity, axis=0) / jnp.where(
        total_mass > 0.0, total_mass, jnp.asarray(1.0, dtype=dtype)
    )
    peculiar = jnp.where(properties.active[:, None], kinematics.velocity - mean_vel, 0.0)
    kinetic_virial = -jnp.sum(
        masses[:, None, None] * contract("pi,pj->pij", peculiar, peculiar),
        axis=0,
    )
    total = contact_stress + kinetic_virial / safe_volume
    return 0.5 * (total + total.T), contact_stress_sym, volume


def _compute_contact_stiffnesses(
    dynamics: PreparedCompliantDEMDynamics,
    batch: DEMContactBatch,
    remapped_history: DEMContactHistory,
    context: DEMContactEvaluationContext,
    contact_active: Array,
    dt_sub: Array,
    /,
) -> tuple[Array, Array]:
    """Extract per-contact normal and tangential stiffnesses ``(k_n, k_t)``."""
    dtype = batch.overlap.dtype
    normal_resp = dynamics.method.contact.normal.evaluate(
        batch,
        remapped_history,
        context.left_inverse_mass,
        context.right_inverse_mass,
        context.left_radius,
        context.right_radius,
        context.left_material,
        context.right_material,
        dynamics.materials,
        dt_sub,
    )
    k_n = jnp.where(contact_active, normal_resp.stiffness.astype(dtype), 0.0)
    k_t = jnp.where(
        contact_active,
        _extract_tangential_stiffness(
            dynamics, batch, context.left_material, context.right_material
        ),
        0.0,
    )
    return k_n, k_t


def _updated_energy_ledger(
    prev_energy: DEMEnergyLedgerState,
    properties: CompliantDEMBodyProperties,
    next_vel: Array,
    contact_energy: Array,
    cell_work: Array,
    /,
) -> DEMEnergyLedgerState:
    dtype = next_vel.dtype
    kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(
        jnp.where(properties.active, properties.masses, 0.0)
        * jnp.sum(next_vel * next_vel, axis=-1)
    )
    return DEMEnergyLedgerState(
        initial_kinetic_energy=prev_energy.initial_kinetic_energy,
        initial_contact_energy=prev_energy.initial_contact_energy,
        initial_gravity_potential=prev_energy.initial_gravity_potential,
        kinetic_energy=kinetic,
        contact_energy=contact_energy,
        gravity_potential=prev_energy.gravity_potential,
        current_boundary_wall_power=prev_energy.current_boundary_wall_power,
        cumulative_particle_contact_work=prev_energy.cumulative_particle_contact_work,
        cumulative_boundary_contact_work=prev_energy.cumulative_boundary_contact_work,
        cumulative_prescribed_wall_work=prev_energy.cumulative_prescribed_wall_work,
        cumulative_gravity_work=prev_energy.cumulative_gravity_work,
        cumulative_external_work=prev_energy.cumulative_external_work,
        cumulative_cell_work=prev_energy.cumulative_cell_work + cell_work,
        cumulative_contact_balance_loss=prev_energy.cumulative_contact_balance_loss,
        cumulative_energy_residual=prev_energy.cumulative_energy_residual,
        last_relative_energy_residual=prev_energy.last_relative_energy_residual,
        contact_births=prev_energy.contact_births,
        contact_deaths=prev_energy.contact_deaths,
        stick_to_slip_events=prev_energy.stick_to_slip_events,
        slip_to_stick_events=prev_energy.slip_to_stick_events,
        accepted_steps=prev_energy.accepted_steps + jnp.asarray(1, dtype=jnp.int32),
    )


def _wrap_fractional_to_cartesian(
    cell: PeriodicCell, fractional: Array, cell_vectors: Array, /
) -> Array:
    dtype = fractional.dtype
    raw_images = jax.lax.stop_gradient(jnp.floor(fractional).astype(jnp.int32))
    wrapped_frac = fractional - jnp.where(cell.periodic_mask, raw_images, 0).astype(dtype)
    return cell.cartesian_with_vectors(wrapped_frac, cell_vectors)


@final
class _RVESnapshot(StrictModule):
    loads: DEMResolvedLoad
    particle_contact: DEMContactResponse
    cauchy_stress: Array
    contact_stress_sym: Array
    contact_energy: Array
    step_dissipation: Array
    normals: Array
    branch_lengths: Array
    normal_stiffness: Array
    tangential_stiffness: Array
    contact_active: Array
    contact_closing_velocity: Array
    volume: Array
    overlap_ok: Array
    successful: Array


def _evaluate_rve_snapshot(
    dynamics: PreparedCompliantDEMDynamics,
    state: DEMRuntimeState,
    velocity_gradient: Array,
    dt_sub: Array,
    /,
    *,
    include_kinetic_stress: bool,
    compute_stiffnesses: bool,
) -> _RVESnapshot:
    """Evaluate periodic contacts, Love-Weber stress, closing velocities, and stiffnesses."""
    cell = dynamics.periodic_cell
    cell_state = state.periodic_cell
    if cell is None or cell_state is None:
        raise RuntimeError("Hierarchical RVE evaluation requires a periodic DEM cell.")
    dtype = state.kinematics.position.dtype
    properties = state.body_properties
    kinematics = state.kinematics
    radii = dynamics.shapes.bounding_radii.astype(dtype) * properties.shape_scale

    neighborhood = dynamics.neighborhood.build(
        kinematics.position, active_mask=properties.active
    )
    pairs = neighborhood.pair_relation
    center_geometry = particle_pair_geometry(
        kinematics.position,
        pairs,
        box=cell,
        cell_vectors=cell_state.vectors,
    )
    geometry_batch = dynamics.shapes.pair_geometry(
        kinematics,
        properties.shape_scale,
        pairs,
        dynamics.pair_key_space,
        maximum_contact_routes=dynamics.contact_capacity,
        center_geometry=center_geometry,
        distance_tolerance=dynamics.method.distance_tolerance,
    )
    geometry = geometry_batch.geometry
    keys = geometry_batch.keys

    # Objective affine contact velocity: symmetric rate D @ l_c cancels rigid spin W.
    rate_of_def = 0.5 * (velocity_gradient + velocity_gradient.T)
    branch = center_geometry.displacement
    affine_sym_vel = contract("ij,cj->ci", rate_of_def, branch)
    affine_n = jnp.sum(affine_sym_vel * geometry.normal, axis=-1)
    affine_t = affine_sym_vel - affine_n[:, None] * geometry.normal
    rel_normal_vel = geometry.normal_velocity + affine_n
    rel_tang_vel = geometry.tangential_velocity + affine_t

    remap = match_particle_pair_keys(
        state.particle_history.pair_keys,
        state.particle_history.valid,
        keys.keys,
        keys.valid,
    )
    remapped_history = remap_dem_contact_history(
        state.particle_history, remap, keys.keys, keys.valid
    )
    left = geometry.left_owner_index
    right = geometry.right_owner_index
    batch = DEMContactBatch(
        geometry.normal,
        geometry.gap,
        geometry.overlap,
        geometry.effective_radius,
        geometry.left_contact_arm,
        geometry.right_contact_arm,
        rel_normal_vel,
        rel_tang_vel,
        kinematics.angular_velocity[left],
        kinematics.angular_velocity[right],
        geometry.valid & properties.active[left] & properties.active[right],
        normal_gradient=geometry.normal_gradient,
        surface_area_weight=geometry.surface_area_weight,
        measure_kind="point_force",
        normal_moment=False,
    )
    context = DEMContactEvaluationContext(
        keys.keys,
        keys.valid,
        remap.continued,
        properties.inverse_masses[left],
        properties.inverse_masses[right],
        radii[left],
        radii[right],
        geometry_batch.left_material_ids,
        geometry_batch.right_material_ids,
        dt_sub,
        -jnp.ones((), dtype=jnp.int32),
    )
    particle_contact = dynamics.contact_model.evaluate(
        batch,
        remapped_history,
        context,
        frame_tolerance=dynamics.method.frame_tolerance,
    )

    pair_load = reduce_rigid_contact(
        geometry,
        particle_contact,
        particle_capacity=dynamics.bodies.capacity,
        ambient_dimension=3,
        angular_dimension=3,
        execution=dynamics.execution,
        precision=dynamics.precision,
    )
    contact_load = RigidBodyLoad(
        pair_load.force.astype(dtype), pair_load.torque.astype(dtype)
    )
    zero_load = RigidBodyLoad(
        jnp.zeros_like(contact_load.force), jnp.zeros_like(contact_load.torque)
    )
    loads = DEMResolvedLoad(
        particle_contact=contact_load,
        boundaries=(),
        gravity=zero_load,
        external=zero_load,
        total=contact_load,
    )

    contact_active = particle_contact.active & pairs.valid & batch.valid
    cauchy_stress, contact_stress_sym, volume = _compute_rve_bulk_stresses(
        particle_contact.pair_force.astype(dtype),
        branch,
        contact_active,
        kinematics,
        properties,
        cell_state.vectors,
        include_kinetic_stress=include_kinetic_stress,
    )

    # Objective contact closing velocity (rigid continuum spin W cancelled by grain co-rotation).
    fluct_rel_vel = kinematics.velocity[left] - kinematics.velocity[right]
    closing_velocity = -(fluct_rel_vel + affine_sym_vel)

    if compute_stiffnesses:
        k_n, k_t = _compute_contact_stiffnesses(
            dynamics, batch, remapped_history, context, contact_active, dt_sub
        )
    else:
        k_n = jnp.zeros_like(batch.overlap)
        k_t = jnp.zeros_like(batch.overlap)

    contact_energy = jnp.sum(particle_contact.elastic_energy.astype(dtype))
    step_dissipation = jnp.sum(
        particle_contact.normal_viscous_endpoint_loss.astype(dtype)
        + particle_contact.normal_plastic_dissipated_work.astype(dtype)
        + particle_contact.tangential_constitutive_loss_estimate.astype(dtype)
        + particle_contact.rotational_dissipated_work.astype(dtype)
        + particle_contact.cohesion_dissipated_work.astype(dtype)
    )
    overlap_ok = (
        particle_contact.maximum_overlap_fraction
        <= dynamics.method.maximum_overlap_fraction
    )
    successful = (
        ~neighborhood.cell_overflow
        & ~neighborhood.pair_overflow
        & ~neighborhood.domain_violation
        & keys.successful
        & remap.successful
        & geometry_batch.successful
        & ~geometry_batch.overflow
        & particle_contact.successful
        & jnp.isfinite(volume)
        & (volume > 0.0)
        & jnp.all(jnp.isfinite(cauchy_stress))
        & tree_allfinite(loads)
    )
    return _RVESnapshot(
        loads=loads,
        particle_contact=particle_contact,
        cauchy_stress=cauchy_stress,
        contact_stress_sym=contact_stress_sym,
        contact_energy=contact_energy,
        step_dissipation=step_dissipation,
        normals=geometry.normal.astype(dtype),
        branch_lengths=center_geometry.distance.astype(dtype),
        normal_stiffness=k_n,
        tangential_stiffness=k_t,
        contact_active=contact_active,
        contact_closing_velocity=closing_velocity,
        volume=volume,
        overlap_ok=overlap_ok,
        successful=successful,
    )


# ---------------------------------------------------------------------------
# Exact Homothetic Substep Advance & Single-Lane Homogenization
# ---------------------------------------------------------------------------


@final
class _SubstepCarry(StrictModule):
    state: DEMRuntimeState
    tail_stresses: Array
    tail_times: Array
    tail_valid: Array
    dissipation_acc: Array
    all_steps_ok: Array


def _advance_rve_substep(
    substep_index: Array,
    carry: _SubstepCarry,
    *,
    dynamics: PreparedCompliantDEMDynamics,
    v_start: Array,
    v_target: Array,
    n_sub: Array,
    dt_sub: Array,
    local_damping: Array,
    include_kinetic_stress: bool,
) -> _SubstepCarry:
    """Advance one exact homothetic periodic DEM substep with zero cell overshoot."""
    cell = dynamics.periodic_cell
    control = dynamics.method.periodic_cell_control
    state = carry.state
    prev_cell = state.periodic_cell
    if cell is None or control is None or prev_cell is None:
        raise RuntimeError("Periodic DEM substep requires an active PeriodicCell.")

    dtype = state.kinematics.position.dtype
    v_curr = prev_cell.vectors
    alpha_next = (
        substep_index.astype(dtype) + jnp.asarray(1.0, dtype=dtype)
    ) / jnp.maximum(n_sub.astype(dtype), jnp.asarray(1.0, dtype=dtype))
    is_last = substep_index == (n_sub - jnp.asarray(1, dtype=jnp.int32))
    v_next = jnp.where(
        is_last,
        v_target,
        (jnp.asarray(1.0, dtype=dtype) - alpha_next) * v_start + alpha_next * v_target,
    )
    safe_dt = jnp.where(dt_sub > 0.0, dt_sub, jnp.asarray(1.0, dtype=dtype))
    dv_dt = (v_next - v_curr) / safe_dt
    l_solve = solve_small_linear(_SOLVE3, v_curr, dv_dt)
    vel_grad_k = l_solve.value.T
    cell_ok, inv_ok = _periodic_cell_certificate(
        cell,
        control,
        v_next,
        dt_sub,
        vel_grad_k,
        dynamics.maximum_interaction_radius,
    )
    v_eval = jnp.where(inv_ok, v_next, v_curr)

    properties = state.body_properties
    mobile = (properties.active & ~dynamics.bodies.fixed_mask)[:, None]
    half = jnp.asarray(0.5, dtype=dtype) * dt_sub

    # First half-kick in cell-comoving fluctuation coordinates.
    damped_force = _cundall_damped_load(
        state.loads.total.force, state.kinematics.velocity, local_damping
    )
    damped_torque = _cundall_damped_load(
        state.loads.total.torque, state.kinematics.angular_velocity, local_damping
    )
    half_vel = state.kinematics.velocity + half * (
        properties.inverse_masses[:, None] * damped_force
    )
    half_ang = state.kinematics.angular_velocity + half * _angular_acceleration(
        dynamics, state.kinematics, properties, damped_torque
    )
    half_vel = jnp.where(mobile, half_vel, 0.0)
    half_ang = jnp.where(mobile, half_ang, 0.0)

    # Drift grain fluctuations and co-rotate grain orientations with continuum spin.
    macro_spin = _spin_vector_from_velocity_gradient(vel_grad_k)
    drifted = rigid_body_drift(
        dynamics.bodies,
        RigidBodyKinematics(
            state.kinematics.position,
            half_vel,
            state.kinematics.orientation,
            half_ang + macro_spin[None, :],
        ),
        dt_sub,
    )
    frac, frac_ok = cell.fractional_with_vectors_with_status(drifted.position, v_curr)
    wrapped_pos = _wrap_fractional_to_cartesian(cell, frac, v_eval)

    staged_cell = DEMPeriodicCellState(
        vectors=v_eval,
        cumulative_work=prev_cell.cumulative_work,
        last_work=prev_cell.last_work,
        successful=prev_cell.successful & cell_ok & l_solve.successful & frac_ok,
    )
    staged_state = DEMRuntimeState(
        kinematics=RigidBodyKinematics(
            wrapped_pos, half_vel, drifted.orientation, half_ang
        ),
        body_properties=properties,
        particle_history=state.particle_history,
        boundary_histories=(),
        neighborhood_cache=None,
        loads=state.loads,
        energy=state.energy,
        periodic_cell=staged_cell,
        liquid=None,
    )
    snap = _evaluate_rve_snapshot(
        dynamics,
        staged_state,
        vel_grad_k,
        dt_sub,
        include_kinetic_stress=include_kinetic_stress,
        compute_stiffnesses=False,
    )

    # Second half-kick with updated contact forces.
    damped_new_force = _cundall_damped_load(
        snap.loads.total.force, half_vel, local_damping
    )
    damped_new_torque = _cundall_damped_load(
        snap.loads.total.torque, half_ang, local_damping
    )
    next_vel = half_vel + half * (properties.inverse_masses[:, None] * damped_new_force)
    next_ang = half_ang + half * _angular_acceleration(
        dynamics, staged_state.kinematics, properties, damped_new_torque
    )
    next_vel = jnp.where(mobile, next_vel, 0.0)
    next_ang = jnp.where(mobile, next_ang, 0.0)

    cell_work = (
        jnp.abs(_cell_determinant_3x3(v_curr))
        * dt_sub
        * jnp.sum(snap.cauchy_stress * vel_grad_k)
    )
    next_cell = DEMPeriodicCellState(
        vectors=v_eval,
        cumulative_work=prev_cell.cumulative_work + cell_work,
        last_work=cell_work,
        successful=staged_cell.successful & snap.successful,
    )
    next_energy = _updated_energy_ledger(
        state.energy, properties, next_vel, snap.contact_energy, cell_work
    )
    next_state = DEMRuntimeState(
        kinematics=RigidBodyKinematics(
            wrapped_pos, next_vel, drifted.orientation, next_ang
        ),
        body_properties=properties,
        particle_history=snap.particle_contact.next_history,
        boundary_histories=(),
        neighborhood_cache=None,
        loads=snap.loads,
        energy=next_energy,
        periodic_cell=next_cell,
        liquid=None,
    )
    t_next = (substep_index.astype(dtype) + jnp.asarray(1.0, dtype=dtype)) * dt_sub
    tail_stresses = jnp.concatenate(
        (carry.tail_stresses[1:], snap.cauchy_stress[None, :, :]), axis=0
    )
    tail_times = jnp.concatenate((carry.tail_times[1:], t_next[None]), axis=0)
    tail_valid = jnp.concatenate(
        (carry.tail_valid[1:], jnp.asarray((True,), dtype=jnp.bool_)), axis=0
    )
    step_ok = (
        l_solve.successful
        & cell_ok
        & frac_ok
        & snap.successful
        & snap.overlap_ok
        & tree_allfinite(next_state)
    )
    return _SubstepCarry(
        state=next_state,
        tail_stresses=tail_stresses,
        tail_times=tail_times,
        tail_valid=tail_valid,
        dissipation_acc=carry.dissipation_acc + snap.step_dissipation,
        all_steps_ok=carry.all_steps_ok & step_ok,
    )


def _snap_state_to_target_cell(
    dynamics: PreparedCompliantDEMDynamics,
    state: DEMRuntimeState,
    v_target: Array,
    /,
) -> tuple[DEMRuntimeState, Array]:
    """Affinely map RVE positions to ``v_target`` when ``dt_macro == 0``."""
    cell = dynamics.periodic_cell
    if cell is None or state.periodic_cell is None:
        raise RuntimeError("Periodic RVE snap requires an active PeriodicCell.")
    v_curr = state.periodic_cell.vectors
    frac, frac_ok = cell.fractional_with_vectors_with_status(
        state.kinematics.position, v_curr
    )
    _, inv_ok = cell.inverse_for_vectors_with_status(v_target)
    v_safe = jnp.where(inv_ok, v_target, v_curr)
    wrapped_pos = _wrap_fractional_to_cartesian(cell, frac, v_safe)
    snapped_cell = DEMPeriodicCellState(
        vectors=v_safe,
        cumulative_work=state.periodic_cell.cumulative_work,
        last_work=state.periodic_cell.last_work,
        successful=state.periodic_cell.successful & frac_ok & inv_ok,
    )
    snapped_state = DEMRuntimeState(
        kinematics=RigidBodyKinematics(
            wrapped_pos,
            state.kinematics.velocity,
            state.kinematics.orientation,
            state.kinematics.angular_velocity,
        ),
        body_properties=state.body_properties,
        particle_history=state.particle_history,
        boundary_histories=(),
        neighborhood_cache=None,
        loads=state.loads,
        energy=state.energy,
        periodic_cell=snapped_cell,
        liquid=None,
    )
    return snapped_state, frac_ok & inv_ok


@final
class _LaneEvaluation(StrictModule):
    first_piola: Array
    first_piola_3d: Array
    cauchy_stress_3d: Array
    cauchy_stress_voigt: Array
    kirchhoff_stress_3d: Array
    trial_state: Array
    reference_energy_density: Array
    maximum_wave_speed: Array
    dissipation_increment: Array
    suggested_step: Array
    cell_matrix: Array
    determinant: Array
    substep_count: Array
    hill_mandel: HillMandelCertificate
    kruyt: KruytTangentEvaluation
    active_contacts: Array
    f_inv_t_3d: Array
    successful: Array
    admissible: Array


def _compute_substep_schedule(
    dt_macro: Array,
    dt_target: Array,
    input_valid: Array,
    maximum_substeps: int,
    /,
) -> tuple[Array, Array, Array]:
    """Compute exact integer substep count ``ceil(dt_macro / dt_target)`` and ``dt_sub``."""
    dtype = dt_macro.dtype
    dt_positive = input_valid & (dt_macro > 0.0) & (dt_target > 0.0)
    raw_n_sub = jnp.where(
        dt_positive,
        jnp.ceil(
            dt_macro
            / jnp.where(dt_target > 0.0, dt_target, jnp.asarray(1.0, dtype=dtype))
        ),
        jnp.asarray(0.0, dtype=dtype),
    )
    substeps_within_cap = raw_n_sub <= jnp.asarray(maximum_substeps, dtype=dtype)
    n_sub = jnp.where(
        dt_positive & substeps_within_cap,
        jnp.maximum(raw_n_sub.astype(jnp.int32), jnp.asarray(1, dtype=jnp.int32)),
        jnp.asarray(0, dtype=jnp.int32),
    )
    dt_sub = jnp.where(
        n_sub > 0,
        dt_macro / jnp.maximum(n_sub.astype(dtype), jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(0.0, dtype=dtype),
    )
    return n_sub, dt_sub, substeps_within_cap


def _finalize_lane_response(
    plan: HierarchicalMPMDEMConstitutivePlan,
    final_state: DEMRuntimeState,
    loop_out: _SubstepCarry,
    *,
    committed_flat: Array,
    f_safe: Array,
    j_safe: Array,
    jacobian: Array,
    f_inv_t_3d: Array,
    rho_ref: Array,
    v_ref: Array,
    v_start: Array,
    v_target: Array,
    n_sub: Array,
    dt_macro: Array,
    dt_sub: Array,
    input_valid: Array,
    substeps_within_cap: Array,
    steps_ok: Array,
    parameters: HierarchicalMPMDEMParameters,
) -> _LaneEvaluation:
    """Compute denoised stress, Hill-Mandel certificate, Kruyt tangent, and CFL limit."""
    dtype = f_safe.dtype
    safe_dt_macro = jnp.where(dt_macro > 0.0, dt_macro, jnp.asarray(1.0, dtype=dtype))
    l_final_solve = solve_small_linear(
        _SOLVE3, v_target, (v_target - v_start) / safe_dt_macro
    )
    l_final = jnp.where(n_sub > 0, l_final_solve.value.T, jnp.zeros((3, 3), dtype=dtype))

    final_snap = _evaluate_rve_snapshot(
        plan.rve_dynamics,
        final_state,
        l_final,
        dt_sub,
        include_kinetic_stress=plan.include_kinetic_stress,
        compute_stiffnesses=True,
    )
    denoised_raw = denoise_stress_tail_window(
        loop_out.tail_stresses,
        loop_out.tail_times,
        denoise_kind=plan.denoise_kind,
        valid_mask=loop_out.tail_valid,
    )
    denoised_sym = 0.5 * (denoised_raw + denoised_raw.T)
    sigma_3d = jnp.where(n_sub > 0, denoised_sym, final_snap.cauchy_stress)
    sigma_voigt = _tensor3_to_voigt6(sigma_3d)

    tau_3d = j_safe * sigma_3d
    p_solve = solve_small_linear(_SOLVE3, f_safe, tau_3d.T)
    first_piola_3d = p_solve.value.T

    hm_cert = certify_hill_mandel_power(
        final_snap.contact_stress_sym,
        l_final,
        final_snap.particle_contact.pair_force.astype(dtype),
        final_snap.contact_closing_velocity,
        final_snap.volume,
        contact_active=final_snap.contact_active,
        power_scale=parameters.hill_mandel_power_scale.astype(dtype),
        tolerance=plan.hill_mandel_tolerance,
    )
    kruyt = kruyt_voigt_tangent_stiffness(
        final_snap.normals,
        final_snap.branch_lengths,
        final_snap.normal_stiffness,
        final_snap.tangential_stiffness,
        final_snap.volume,
        active=final_snap.contact_active,
    )

    gershgorin_modulus = jnp.max(jnp.sum(jnp.abs(kruyt.voigt_matrix), axis=-1))
    effective_modulus = jnp.maximum(
        gershgorin_modulus, parameters.minimum_wave_modulus.astype(dtype)
    )
    safe_rho = jnp.where(input_valid, rho_ref, jnp.asarray(1.0, dtype=dtype))
    mod_pos = effective_modulus > jnp.asarray(0.0, dtype=dtype)
    wave_speed = jnp.where(
        mod_pos,
        jnp.sqrt(
            jnp.where(mod_pos, effective_modulus, jnp.asarray(1.0, dtype=dtype))
            / safe_rho
        ),
        jnp.asarray(0.0, dtype=dtype),
    )
    if final_state.periodic_cell is None:
        raise RuntimeError("Final DEM RVE state lacks a periodic_cell.")
    h_final = final_state.periodic_cell.vectors.T
    dt_rve = rve_cfl_step_limit(
        l_final,
        h_final,
        plan.minimum_grain_radius.astype(dtype),
        displacement_limit_fraction=parameters.displacement_limit_fraction.astype(dtype),
    )

    v_ref_vol = jnp.abs(_cell_determinant_3x3(v_ref))
    energy_density = final_snap.contact_energy / v_ref_vol
    dissipation_density = loop_out.dissipation_acc / v_ref_vol
    trial_flat = _pack_single_rve_state(final_state, f_safe, sigma_voigt, dtype)

    hm_ok = (
        hm_cert.certified
        if plan.enforce_hill_mandel
        else jnp.isfinite(hm_cert.power_residual)
    )
    valid = (
        input_valid
        & substeps_within_cap
        & steps_ok
        & jnp.where(n_sub > 0, l_final_solve.successful, jnp.asarray(True))
        & final_snap.successful
        & final_snap.overlap_ok
        & p_solve.successful
        & kruyt.successful
        & hm_ok
        & jnp.all(jnp.isfinite(first_piola_3d))
        & jnp.all(jnp.isfinite(trial_flat))
        & jnp.isfinite(wave_speed)
        & jnp.isfinite(dt_rve)
    )
    first_piola_3d_out = jnp.where(valid, first_piola_3d, jnp.zeros_like(first_piola_3d))
    return _LaneEvaluation(
        first_piola=first_piola_3d_out[: plan.dimension, : plan.dimension],
        first_piola_3d=first_piola_3d_out,
        cauchy_stress_3d=sigma_3d,
        cauchy_stress_voigt=sigma_voigt,
        kirchhoff_stress_3d=tau_3d,
        trial_state=jnp.where(valid, trial_flat, committed_flat),
        reference_energy_density=jnp.where(
            valid, energy_density, jnp.asarray(0.0, dtype=dtype)
        ),
        maximum_wave_speed=jnp.where(valid, wave_speed, jnp.asarray(0.0, dtype=dtype)),
        dissipation_increment=jnp.where(
            valid, dissipation_density, jnp.asarray(0.0, dtype=dtype)
        ),
        suggested_step=jnp.where(valid, dt_rve, jnp.asarray(jnp.inf, dtype=dtype)),
        cell_matrix=h_final,
        determinant=jacobian,
        substep_count=n_sub,
        hill_mandel=hm_cert,
        kruyt=kruyt,
        active_contacts=jnp.sum(final_snap.contact_active.astype(jnp.int32)),
        f_inv_t_3d=f_inv_t_3d,
        successful=valid,
        admissible=valid,
    )


def _evaluate_single_lane(
    plan: HierarchicalMPMDEMConstitutivePlan,
    deformation_in: Array,
    committed_flat: Array,
    rho_ref: Array,
    parameters: HierarchicalMPMDEMParameters,
    dt_macro: Array,
    /,
) -> _LaneEvaluation:
    """Evaluate one MPM material point's 3-D periodic DEM RVE lane."""
    dtype = deformation_in.dtype
    eye3 = jnp.eye(3, dtype=dtype)
    f_target = _embed_deformation_gradient_3d(deformation_in, plan.dimension)
    jacobian = determinant_small_linear(_SOLVE3, f_target)
    f_inv_solve = solve_small_linear(_SOLVE3, f_target, eye3)
    input_valid = (
        jnp.all(jnp.isfinite(f_target))
        & f_inv_solve.successful
        & jnp.isfinite(jacobian)
        & (jacobian > 0.0)
        & jnp.isfinite(rho_ref)
        & (rho_ref > 0.0)
        & jnp.isfinite(dt_macro)
        & (dt_macro >= 0.0)
        & jnp.all(jnp.isfinite(committed_flat))
    )
    f_safe = jnp.where(input_valid, f_target, eye3)
    j_safe = jnp.where(input_valid, jacobian, jnp.asarray(1.0, dtype=dtype))
    f_inv_t_3d = jnp.where(input_valid, f_inv_solve.value, eye3).T

    rve_state0, _, _ = _unpack_single_rve_state(
        committed_flat,
        plan.template_rve_state,
        plan._packer_spec,
        plan._packer_treedef,
    )
    if rve_state0.periodic_cell is None:
        raise RuntimeError("Unpacked DEM RVE state lacks a periodic_cell.")
    v_start = rve_state0.periodic_cell.vectors
    v_ref = plan.reference_cell_matrix.astype(dtype).T
    v_target = contract("ki,ji->kj", v_ref, f_safe)

    n_sub, dt_sub, substeps_within_cap = _compute_substep_schedule(
        dt_macro,
        parameters.dt_dem_target.astype(dtype),
        input_valid,
        plan.maximum_substeps,
    )
    window = plan.tail_window
    init_carry = _SubstepCarry(
        state=rve_state0,
        tail_stresses=jnp.zeros((window, 3, 3), dtype=dtype),
        tail_times=jnp.zeros((window,), dtype=dtype),
        tail_valid=jnp.zeros((window,), dtype=jnp.bool_),
        dissipation_acc=jnp.asarray(0.0, dtype=dtype),
        all_steps_ok=jnp.asarray(True),
    )
    local_damping = parameters.local_damping.astype(dtype)

    def body(substep_idx: Array, carry: _SubstepCarry) -> _SubstepCarry:
        return _advance_rve_substep(
            substep_idx,
            carry,
            dynamics=plan.rve_dynamics,
            v_start=v_start,
            v_target=v_target,
            n_sub=n_sub,
            dt_sub=dt_sub,
            local_damping=local_damping,
            include_kinetic_stress=plan.include_kinetic_stress,
        )

    loop_out = jax.lax.fori_loop(0, n_sub, body, init_carry)
    snapped_state, snap_ok = _snap_state_to_target_cell(
        plan.rve_dynamics, rve_state0, v_target
    )
    final_state = jax.tree.map(
        lambda after, snapped: jnp.where(n_sub > 0, after, snapped),
        loop_out.state,
        snapped_state,
    )
    steps_ok = jnp.where(n_sub > 0, loop_out.all_steps_ok, snap_ok)
    return _finalize_lane_response(
        plan,
        final_state,
        loop_out,
        committed_flat=committed_flat,
        f_safe=f_safe,
        j_safe=j_safe,
        jacobian=jacobian,
        f_inv_t_3d=f_inv_t_3d,
        rho_ref=rho_ref,
        v_ref=v_ref,
        v_start=v_start,
        v_target=v_target,
        n_sub=n_sub,
        dt_macro=dt_macro,
        dt_sub=dt_sub,
        input_valid=input_valid,
        substeps_within_cap=substeps_within_cap,
        steps_ok=steps_ok,
        parameters=parameters,
    )


def _execute_batched_lanes(
    batch_plan: DEMBatchExecutionPlan,
    plan: HierarchicalMPMDEMConstitutivePlan,
    deformations: Array,
    committed: Array,
    densities: Array,
    parameters: HierarchicalMPMDEMParameters,
    dt_macro: Array,
    /,
) -> _LaneEvaluation:
    """Dispatch batched MPM x DEM RVE lanes under the configured DEMBatchExecutionPlan."""
    mode = batch_plan.mode

    def run_lane(f_i: Array, state_i: Array, rho_i: Array) -> _LaneEvaluation:
        return _evaluate_single_lane(plan, f_i, state_i, rho_i, parameters, dt_macro)

    match mode:
        case (
            DEMBatchExecutionMode.REFERENCE_VMAP
            | DEMBatchExecutionMode.UNIFORM_REBUILD
            | DEMBatchExecutionMode.ALWAYS_BUILD
        ):
            return jax.vmap(run_lane)(deformations, committed, densities)
        case _:
            assert_never(mode)


def _first_piola_tangent_from_kruyt(
    kruyt_tensor: Array,
    f_inv_t_3d: Array,
    jacobian: Array,
    sigma_3d: Array,
    *,
    dimension: int,
    include_geometric_tangent: bool,
) -> Array:
    """Convert spatial Kruyt tangent ``C_ijkl`` to First Piola tangent ``dP_iJ/dF_kL``."""
    a_mat = contract(
        "...imkn,...mj,...nl->...ijkl",
        jacobian[..., None, None, None, None] * kruyt_tensor,
        f_inv_t_3d,
        f_inv_t_3d,
    )
    if include_geometric_tangent:
        second_piola = contract(
            "...mi,...mn,...nj->...ij",
            f_inv_t_3d,
            jacobian[..., None, None] * sigma_3d,
            f_inv_t_3d,
        )
        eye3 = jnp.eye(3, dtype=kruyt_tensor.dtype)
        a_geom = contract("ik,...jl->...ijkl", eye3, second_piola)
        tangent_3d = a_mat + a_geom
    else:
        tangent_3d = a_mat
    return tangent_3d[..., :dimension, :dimension, :dimension, :dimension]


# ---------------------------------------------------------------------------
# FE2Plan Micro-Solver Adapter
# ---------------------------------------------------------------------------


@final
class DEMRVEMicroSolver(StrictModule, NonTrainableState):
    """Callable PyTree micro-solver adapting one DEM RVE lane to :class:`FE2Plan`."""

    plan: HierarchicalMPMDEMConstitutivePlan
    committed_state: Array
    parameters: HierarchicalMPMDEMParameters
    reference_density: Array
    step_size: Array

    def __call__(self, macro_input: Array, /) -> FE2Result:
        value = jnp.asarray(macro_input)
        dtype = value.dtype
        if not jnp.issubdtype(dtype, jnp.inexact):
            dtype = jnp.dtype(jnp.float64)
            value = value.astype(dtype)
        committed = self.committed_state.astype(dtype)
        _, f_prev, _ = _unpack_single_rve_state(
            committed,
            self.plan.template_rve_state,
            self.plan._packer_spec,
            self.plan._packer_treedef,
        )
        if value.shape == (6,):
            strain_inc = _engineering_voigt6_to_strain_tensor3(value)
            f_target_3d = (jnp.eye(3, dtype=dtype) + strain_inc) @ f_prev
        elif value.shape == (3, 3):
            f_target_3d = value
        else:
            raise ValueError(
                "DEMRVEMicroSolver expects a (6,) engineering Voigt strain increment "
                "or a (3, 3) deformation gradient."
            )
        if self.plan.dimension == 2:
            plane_strain_defect = jnp.maximum(
                jnp.abs(f_target_3d[2, 2] - jnp.asarray(1.0, dtype=dtype)),
                jnp.maximum(
                    jnp.max(jnp.abs(f_target_3d[2, :2])),
                    jnp.max(jnp.abs(f_target_3d[:2, 2])),
                ),
            )
            tol_2d = jnp.asarray(1.0e-12, dtype=dtype)
            if isinstance(plane_strain_defect, jax.core.Tracer):
                f_target_3d = eqx.error_if(
                    f_target_3d,
                    plane_strain_defect > tol_2d,
                    "2-D plane-strain DEMRVEMicroSolver requires zero out-of-plane deformation.",
                )
            elif bool(plane_strain_defect > tol_2d):
                raise ValueError(
                    "2-D plane-strain DEMRVEMicroSolver requires zero out-of-plane "
                    "deformation (F_22 == 1 and F_20 == F_21 == F_02 == F_12 == 0)."
                )
        f_in = f_target_3d[: self.plan.dimension, : self.plan.dimension]
        lane = _evaluate_single_lane(
            self.plan,
            f_in,
            committed,
            self.reference_density.astype(dtype),
            self.parameters,
            self.step_size.astype(dtype),
        )
        return FE2Result(
            average_stress=lane.cauchy_stress_voigt,
            consistent_tangent=lane.kruyt.voigt_matrix,
            micro_residual_norm=lane.hill_mandel.power_residual,
        )


# ---------------------------------------------------------------------------
# Hierarchical MPM x DEM Constitutive Plan
# ---------------------------------------------------------------------------


def _validate_hierarchical_rve(
    rve_dynamics: PreparedCompliantDEMDynamics,
    template_rve_state: DEMRuntimeState,
    /,
) -> tuple[Array, Array]:
    """Validate 3-D periodic sphere DEM RVE contract and return ``(H_0, R_min)``."""
    if rve_dynamics.bodies.ambient_dimension != 3:
        raise ValueError(
            "HierarchicalMPMDEMConstitutivePlan requires a 3-D periodic DEM RVE "
            "(including for 2-D plane strain to preserve out-of-plane sigma_zz)."
        )
    if rve_dynamics.shapes.shape_kind != "sphere":
        raise ValueError("Hierarchical DEM RVE requires sphere contact shapes.")
    if (
        rve_dynamics.periodic_cell is None
        or not rve_dynamics.periodic_cell.fully_periodic
        or rve_dynamics.method.periodic_cell_control is None
    ):
        raise ValueError(
            "Hierarchical DEM RVE requires a fully periodic PeriodicCell with "
            "DEMPeriodicCellControlPlan."
        )
    if (
        rve_dynamics.barriers
        or rve_dynamics.walls
        or rve_dynamics.method.liquid_process is not None
    ):
        raise ValueError(
            "Hierarchical periodic DEM RVE does not support barriers, walls, or liquid processes."
        )
    _validate_supported_tangential_law(rve_dynamics)
    if template_rve_state.periodic_cell is None:
        raise ValueError("template_rve_state must carry an initialized periodic_cell.")
    if not isinstance(rve_dynamics.neighborhood, PreparedDenseParticleNeighborhood):
        raise ValueError(
            "HierarchicalMPMDEMConstitutivePlan requires PreparedDenseParticleNeighborhood "
            "for fixed-order lossless contact-history packing."
        )
    if (
        template_rve_state.neighborhood_cache is not None
        or template_rve_state.liquid is not None
    ):
        raise ValueError(
            "template_rve_state must use dense periodic pairs without Verlet cache or liquid state."
        )
    if template_rve_state.body_properties.shape_id != rve_dynamics.shapes.shape_id:
        raise ValueError("template_rve_state belongs to a different DEM shape set.")
    h_ref = template_rve_state.periodic_cell.vectors.T
    active = template_rve_state.body_properties.active
    radii = (
        rve_dynamics.shapes.bounding_radii
        * template_rve_state.body_properties.shape_scale
    )
    min_radius = jnp.min(jnp.where(active, radii, jnp.inf))
    if not bool(jnp.isfinite(min_radius) & (min_radius > 0.0)):
        raise ValueError(
            "DEM RVE requires at least one active grain with positive radius."
        )
    return h_ref, min_radius


@final
class HierarchicalMPMDEMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """GPU-batched hierarchical MPM x DEM constitutive law for 2-D plane strain or 3-D MPM.

    Each MPM material point owns an independent lane of a 3-D periodic DEM RVE
    packed into its fixed-shape ``material_state`` leaf and executed via ``jax.vmap``.
    """

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)
    rve_dynamics: PreparedCompliantDEMDynamics
    template_rve_state: DEMRuntimeState
    reference_cell_matrix: Array
    minimum_grain_radius: Array
    initial_cauchy_voigt: Array
    batch_plan: DEMBatchExecutionPlan
    denoise_kind: TailWindowDenoiseKind = eqx.field(static=True)
    tail_window: int = eqx.field(static=True)
    hill_mandel_tolerance: float = eqx.field(static=True)
    enforce_hill_mandel: bool = eqx.field(static=True)
    include_kinetic_stress: bool = eqx.field(static=True)
    include_geometric_tangent: bool = eqx.field(static=True)
    maximum_substeps: int = eqx.field(static=True)
    _packer_spec: tuple[tuple[int, int, tuple[int, ...], str], ...] = eqx.field(
        static=True
    )
    _packer_treedef: PyTreeDef = eqx.field(static=True)

    @checked
    def __init__(
        self,
        dimension: int,
        rve_dynamics: PreparedCompliantDEMDynamics,
        template_rve_state: DEMRuntimeState,
        /,
        *,
        batch_plan: DEMBatchExecutionPlan | None = None,
        denoise_kind: TailWindowDenoiseKind = "weighted-ols",
        tail_window: int = 8,
        hill_mandel_tolerance: float = 0.1,
        enforce_hill_mandel: bool = True,
        include_kinetic_stress: bool = True,
        include_geometric_tangent: bool = True,
        maximum_substeps: int = 4096,
        plan_id: str | None = None,
    ) -> None:
        dim = int(dimension)
        if dim not in (2, 3):
            raise ValueError(
                "HierarchicalMPMDEMConstitutivePlan supports dimension 2 (plane strain) or 3."
            )
        h_ref, min_radius = _validate_hierarchical_rve(rve_dynamics, template_rve_state)
        selected_denoise = parse(denoise_kind, TailWindowDenoiseKind, "denoise_kind")
        window = int(tail_window)
        hm_tol = float(hill_mandel_tolerance)
        max_sub = int(maximum_substeps)
        if window <= 0 or max_sub <= 0:
            raise ValueError(
                "tail_window and maximum_substeps must be positive integers."
            )
        if not np.isfinite(hm_tol) or hm_tol < 0.0:
            raise ValueError("hill_mandel_tolerance must be finite and nonnegative.")
        batch_plan_ = (
            DEMBatchExecutionPlan(DEMBatchExecutionMode.REFERENCE_VMAP)
            if batch_plan is None
            else batch_plan
        )
        if not isinstance(batch_plan_, DEMBatchExecutionPlan):
            raise TypeError("batch_plan must be a DEMBatchExecutionPlan or None.")

        init_snap = _evaluate_rve_snapshot(
            rve_dynamics,
            template_rve_state,
            jnp.zeros((3, 3), dtype=h_ref.dtype),
            jnp.zeros((), dtype=h_ref.dtype),
            include_kinetic_stress=bool(include_kinetic_stress),
            compute_stiffnesses=False,
        )
        init_voigt = _tensor3_to_voigt6(init_snap.cauchy_stress)
        packer_spec, packer_treedef, state_width = _build_packer_spec(template_rve_state)
        kinematics_: MPMKinematics = "plane_strain" if dim == 2 else "three_dimensional"
        capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        generated = canonical_fingerprint(
            {
                "kind": "hierarchical-mpm-dem-constitutive",
                "dimension": dim,
                "kinematics": kinematics_,
                "rve_dynamics": rve_dynamics.prepared_id,
                "batch_plan": batch_plan_.plan_id,
                "reference_cell": array_tree_fingerprint(np.asarray(h_ref)),
                "denoise_kind": selected_denoise,
                "tail_window": window,
                "hill_mandel_tolerance": hm_tol,
                "enforce_hill_mandel": bool(enforce_hill_mandel),
                "include_kinetic_stress": bool(include_kinetic_stress),
                "include_geometric_tangent": bool(include_geometric_tangent),
                "maximum_substeps": max_sub,
                "state_width": state_width,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")

        self.dimension = dim
        self.kinematics = kinematics_
        self.state_shape = (state_width,)
        self.capabilities = capabilities
        self.plan_id = identifier
        self.rve_dynamics = rve_dynamics
        self.template_rve_state = template_rve_state
        self.reference_cell_matrix = h_ref
        self.minimum_grain_radius = min_radius
        self.initial_cauchy_voigt = init_voigt
        self.batch_plan = batch_plan_
        self.denoise_kind = selected_denoise
        self.tail_window = window
        self.hill_mandel_tolerance = hm_tol
        self.enforce_hill_mandel = bool(enforce_hill_mandel)
        self.include_kinetic_stress = bool(include_kinetic_stress)
        self.include_geometric_tangent = bool(include_geometric_tangent)
        self.maximum_substeps = max_sub
        self._packer_spec = packer_spec
        self._packer_treedef = packer_treedef

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        target_dtype = jnp.dtype(dtype)
        if not jnp.issubdtype(target_dtype, jnp.floating):
            raise TypeError("Hierarchical MPM x DEM state requires a floating dtype.")
        eye3 = jnp.eye(3, dtype=target_dtype)
        single = _pack_single_rve_state(
            self.template_rve_state,
            eye3,
            self.initial_cauchy_voigt.astype(target_dtype),
            target_dtype,
        )
        return jnp.broadcast_to(single, tuple(batch_shape) + self.state_shape)

    def pack_state(
        self,
        rve_state: DEMRuntimeState,
        deformation_gradient: ArrayLike | None = None,
        cauchy_stress_voigt: ArrayLike | None = None,
        /,
        *,
        dtype: DTypeLike | None = None,
    ) -> Array:
        """Pack one or batched ``DEMRuntimeState`` values into MPM ``material_state`` layout."""
        if not isinstance(rve_state, DEMRuntimeState):
            raise TypeError("rve_state must be a DEMRuntimeState.")
        pos = rve_state.kinematics.position
        target_dtype = pos.dtype if dtype is None else jnp.dtype(dtype)
        if pos.ndim == 2:
            f_3d = (
                jnp.eye(3, dtype=target_dtype)
                if deformation_gradient is None
                else jnp.asarray(deformation_gradient, dtype=target_dtype)
            )
            voigt = (
                self.initial_cauchy_voigt.astype(target_dtype)
                if cauchy_stress_voigt is None
                else jnp.asarray(cauchy_stress_voigt, dtype=target_dtype)
            )
            if f_3d.shape != (3, 3) or voigt.shape != (6,):
                raise ValueError(
                    "Single-lane pack_state requires (3, 3) F and (6,) Voigt stress."
                )
            return _pack_single_rve_state(rve_state, f_3d, voigt, target_dtype)
        if pos.ndim == 3:
            batch = pos.shape[0]
            f_3d = (
                jnp.broadcast_to(jnp.eye(3, dtype=target_dtype), (batch, 3, 3))
                if deformation_gradient is None
                else jnp.asarray(deformation_gradient, dtype=target_dtype)
            )
            voigt = (
                jnp.broadcast_to(
                    self.initial_cauchy_voigt.astype(target_dtype), (batch, 6)
                )
                if cauchy_stress_voigt is None
                else jnp.asarray(cauchy_stress_voigt, dtype=target_dtype)
            )
            if f_3d.shape != (batch, 3, 3) or voigt.shape != (batch, 6):
                raise ValueError(
                    "Batched pack_state requires (batch, 3, 3) F and (batch, 6) Voigt stress."
                )
            return jax.vmap(
                lambda state_i, f_i, s_i: _pack_single_rve_state(
                    state_i, f_i, s_i, target_dtype
                )
            )(rve_state, f_3d, voigt)
        raise ValueError("rve_state position must have shape (N, 3) or (batch, N, 3).")

    def unpack_state(self, committed_state: ArrayLike, /) -> HierarchicalRVEUnpackedState:
        """Unpack one or batched ``material_state`` arrays into DEM RVE states."""
        state_arr = jnp.asarray(committed_state)
        if state_arr.ndim < 1 or state_arr.shape[-1:] != self.state_shape:
            raise ValueError(f"committed_state must end in {self.state_shape}.")
        if state_arr.ndim == 1:
            rve_state, f_prev, voigt = _unpack_single_rve_state(
                state_arr,
                self.template_rve_state,
                self._packer_spec,
                self._packer_treedef,
            )
            if rve_state.periodic_cell is None:
                raise RuntimeError("Unpacked DEM RVE state lacks a periodic_cell.")
            return HierarchicalRVEUnpackedState(
                rve_state=rve_state,
                deformation_gradient=f_prev,
                cauchy_stress_voigt=voigt,
                cell_matrix=rve_state.periodic_cell.vectors.T,
            )
        batch_shape = state_arr.shape[:-1]
        flat_batch = state_arr.reshape((prod(batch_shape), self.state_shape[0]))
        rve_b, f_b, v_b = jax.vmap(
            lambda row: _unpack_single_rve_state(
                row,
                self.template_rve_state,
                self._packer_spec,
                self._packer_treedef,
            )
        )(flat_batch)
        if rve_b.periodic_cell is None:
            raise RuntimeError("Unpacked batched DEM RVE state lacks periodic_cell.")
        h_b = jnp.swapaxes(rve_b.periodic_cell.vectors, -1, -2)
        if len(batch_shape) == 1:
            return HierarchicalRVEUnpackedState(
                rve_state=rve_b,
                deformation_gradient=f_b,
                cauchy_stress_voigt=v_b,
                cell_matrix=h_b,
            )
        rve_shaped = jax.tree.map(
            lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), rve_b
        )
        return HierarchicalRVEUnpackedState(
            rve_state=rve_shaped,
            deformation_gradient=f_b.reshape(batch_shape + (3, 3)),
            cauchy_stress_voigt=v_b.reshape(batch_shape + (6,)),
            cell_matrix=h_b.reshape(batch_shape + (3, 3)),
        )

    @checked
    def as_fe2_plan(
        self,
        committed_state: ArrayLike,
        parameters: HierarchicalMPMDEMParameters,
        /,
        *,
        reference_density: ArrayLike = 1.0,
        step_size: ArrayLike = 1.0e-3,
    ) -> FE2Plan:
        """Bind a single-point DEM RVE lane as a canonical :class:`FE2Plan`."""
        flat = jnp.asarray(committed_state)
        if flat.shape != self.state_shape:
            raise ValueError(
                f"Single-lane committed_state must have shape {self.state_shape}."
            )
        rho = jnp.asarray(reference_density, dtype=flat.dtype)
        dt = jnp.asarray(step_size, dtype=flat.dtype)
        if rho.shape != () or dt.shape != ():
            raise ValueError("reference_density and step_size must be scalars.")
        solver = DEMRVEMicroSolver(self, flat, parameters, rho, dt)
        return FE2Plan(
            solver,
            plan_id=canonical_fingerprint(
                {"kind": "hierarchical-mpm-dem-fe2-plan", "constitutive": self.plan_id}
            ),
        )

    def _run_lanes(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: HierarchicalMPMDEMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> tuple[_LaneEvaluation, tuple[int, ...]]:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if not jnp.issubdtype(deformation.dtype, jnp.inexact):
            deformation = deformation.astype(jnp.float64)
        dtype = deformation.dtype
        if deformation.ndim < 2 or deformation.shape[-2:] != (
            self.dimension,
            self.dimension,
        ):
            raise ValueError(
                "Deformation gradients must end in the constitutive dimension."
            )
        batch_shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=dtype)
        if history.shape != batch_shape + self.state_shape:
            raise ValueError(
                f"Material history must have shape {batch_shape + self.state_shape}."
            )
        density = jnp.asarray(reference_density, dtype=dtype)
        if density.shape != batch_shape:
            raise ValueError(f"Reference density must have shape {batch_shape}.")
        dt_macro = jnp.asarray(step_size, dtype=dtype)
        if dt_macro.shape != ():
            raise ValueError("step_size must be a scalar.")

        if not batch_shape:
            lane = _evaluate_single_lane(
                self, deformation, history, density, parameters, dt_macro
            )
            return lane, batch_shape
        flat_count = prod(batch_shape)
        lane_flat = _execute_batched_lanes(
            self.batch_plan,
            self,
            deformation.reshape((flat_count, self.dimension, self.dimension)),
            history.reshape((flat_count, self.state_shape[0])),
            density.reshape((flat_count,)),
            parameters,
            dt_macro,
        )
        if len(batch_shape) == 1:
            return lane_flat, batch_shape
        reshaped = jax.tree.map(
            lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), lane_flat
        )
        return reshaped, batch_shape

    def _build_response(self, lane: _LaneEvaluation, /) -> MPMConstitutiveResponse:
        return MPMConstitutiveResponse(
            lane.first_piola,
            lane.trial_state,
            lane.reference_energy_density,
            lane.maximum_wave_speed,
            dissipation_increment=lane.dissipation_increment,
            branch_code=jnp.where(
                lane.active_contacts > 0,
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            suggested_step=lane.suggested_step,
            successful=lane.successful,
            admissible=lane.admissible,
            diagnostics={
                "cauchy_stress_3d": lane.cauchy_stress_3d,
                "cauchy_stress_voigt": lane.cauchy_stress_voigt,
                "kirchhoff_stress_3d": lane.kirchhoff_stress_3d,
                "first_piola_3d": lane.first_piola_3d,
                "out_of_plane_stress": lane.cauchy_stress_3d[..., 2, 2],
                "cell_matrix": lane.cell_matrix,
                "determinant": lane.determinant,
                "substep_count": lane.substep_count,
                "dt_rve": lane.suggested_step,
                "hill_mandel_macro_power": lane.hill_mandel.macro_power,
                "hill_mandel_micro_power": lane.hill_mandel.micro_power,
                "hill_mandel_residual": lane.hill_mandel.power_residual,
                "hill_mandel_certified": lane.hill_mandel.certified,
                "kruyt_voigt_tangent": lane.kruyt.voigt_matrix,
                "kruyt_symmetry_defect": lane.kruyt.symmetry_defect,
                "active_contacts": lane.active_contacts,
            },
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: HierarchicalMPMDEMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        lane, _ = self._run_lanes(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        return self._build_response(lane)

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: HierarchicalMPMDEMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        lane, _ = self._run_lanes(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        response = self._build_response(lane)
        tangent = _first_piola_tangent_from_kruyt(
            lane.kruyt.tensor,
            lane.f_inv_t_3d,
            lane.determinant,
            lane.cauchy_stress_3d,
            dimension=self.dimension,
            include_geometric_tangent=self.include_geometric_tangent,
        )
        tangent_ok = (
            response.successful
            & lane.kruyt.successful
            & jnp.all(jnp.isfinite(tangent), axis=(-4, -3, -2, -1))
        )
        tangent_out = jnp.where(
            tangent_ok[..., None, None, None, None], tangent, jnp.zeros_like(tangent)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent_out, tangent_ok)


__all__ = [
    "DEMRVEMicroSolver",
    "HierarchicalMPMDEMConstitutivePlan",
    "HierarchicalMPMDEMParameters",
    "HierarchicalRVEUnpackedState",
    "HillMandelCertificate",
    "TailWindowDenoiseKind",
    "certify_hill_mandel_power",
    "denoise_stress_tail_window",
    "rve_cfl_step_limit",
]
