#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, final, Protocol, runtime_checkable, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.linalg as la
from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._precision import PrecisionEvidenceEnvelope
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...rheology import GeneralizedNewtonianLaw, MuILaw, MuIParameters
from ...typing import checked
from .._core import (
    DiscretizationCapability,
    DiscretizationKey,
    DiscretizationRole,
    PreparationReport,
    resolved_identifier,
)
from ._assembly import ParticleInteractionLedger
from ._bipartite_neighborhood import (
    BipartiteNeighborhoodState,
    DenseBipartiteParticleNeighborhoodPlan,
    PreparedCellListBipartiteParticleNeighborhood,
    PreparedDenseBipartiteParticleNeighborhood,
)
from ._core import ParticleDiscretization
from ._free_surface import (
    detect_free_surface,
    FreeSurfaceDetectionPlan,
    FreeSurfaceOperatorCorrectionPlan,
    FreeSurfacePressurePlan,
    FreeSurfaceState,
)
from ._graph import particle_graph_view
from ._neighborhood import (
    AbstractPreparedParticleNeighborhood,
    ParticleNeighborhoodState,
)
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_density import AbstractSPHDensityPlan, ContinuityDensityPlan
from ._sph_operators import (
    NonNewtonianWallShearState,
    sph_continuity_density_rate,
    sph_morris_viscous_force,
    sph_summation_density,
    sph_symmetric_pressure_gradient,
    sph_velocity_gradient,
    SPHViscousForceResult,
)
from ._sph_state import WeaklyCompressibleSPHStateLayout
from ._sph_viscosity import (
    AbstractSPHViscosityPlan,
    DeviatoricStressDivergencePlan,
    HarmonicApparentViscosityPlan,
    ImplicitWeilerViscosityPlan,
    ImplicitWeilerViscosityResult,
    MorrisViscosityPlan,
    WeilerSDFBoundaryState,
)
from ._stabilization import (
    AbstractSPHDensityDiffusionPlan,
    ArtificialViscosityResult,
    MonaghanArtificialViscosityPlan,
    sph_artificial_viscosity_force,
    sph_density_diffusion_rate,
    sph_first_order_correction,
    SPHDensityDiffusionResult,
    SPHFirstOrderGradientCorrectionPlan,
)
from ._wall import (
    AdamiWallBoundaryPlan,
    evaluate_wall_interaction,
    PreparedWallParticles,
    PrescribedWallMotion,
    WallInteractionResult,
)


if TYPE_CHECKING:
    from ...graph import GraphIR


type ExternalParticleAcceleration = Callable[[Array, Array, Array, Array, Any], ArrayLike]
type PreparedBipartiteNeighborhood = (
    PreparedDenseBipartiteParticleNeighborhood
    | PreparedCellListBipartiteParticleNeighborhood
)


class BarotropicMaterialProtocol(Protocol):
    """Structural contract for barotropic SPH fluid equations of state."""

    material_id: str

    def pressure(self, density: Array, /) -> Array: ...

    def density_from_pressure(self, pressure: Array, /) -> Array: ...

    def sound_speed(self, density: Array, /) -> Array: ...

    def specific_internal_energy(self, density: Array, /) -> Array: ...

    def admissible(self, density: Array, /) -> Array: ...


@runtime_checkable
class _ReferenceDensityMaterial(Protocol):
    reference_density: float


def _material_reference_density(
    material: BarotropicMaterialProtocol, dtype: DTypeLike, /
) -> Array:
    if isinstance(material, _ReferenceDensityMaterial):
        return jnp.asarray(material.reference_density, dtype=dtype)
    return material.density_from_pressure(jnp.asarray(0.0, dtype=dtype)).astype(dtype)


def pade11_density_step(
    rho: ArrayLike,
    drho_dt: ArrayLike,
    dt: ArrayLike,
    /,
) -> Array:
    """Strictly positive 2nd-order Padé(1,1) multiplicative density update.

    Uses the smooth scaling-invariant Padé(1,1) exponential approximation
    ``rho * ((1 + u) / (1 - u))**m`` with ``z = dt * drho_dt / rho``,
    ``m = sqrt(1 + z^2)``, and ``u = z / (2 * m)``. For small ``|z|`` this
    matches ``rho * (1 + 0.5 * z) / (1 - 0.5 * z)`` to ``O(z^5)`` and
    ``rho * exp(z)`` to ``O(z^3)``, while remaining strictly positive,
    strictly monotone, time-reversible, and infinitely differentiable for all
    expansion and compression rates.
    """
    rho_raw = jnp.asarray(rho)
    rate_raw = jnp.asarray(drho_dt)
    dt_raw = jnp.asarray(dt)
    dtype = jnp.dtype(
        np.result_type(rho_raw.dtype, rate_raw.dtype, dt_raw.dtype, np.float32)
    )
    rho_ = rho_raw.astype(dtype)
    rate_ = rate_raw.astype(dtype)
    dt_ = dt_raw.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    rho_ = eqx.error_if(
        rho_,
        jnp.any(~jnp.isfinite(rho_) | (rho_ <= zero)),
        "Density must be finite and strictly positive.",
    )
    rate_ = eqx.error_if(
        rate_,
        jnp.any(~jnp.isfinite(rate_)),
        "Density rate must be finite.",
    )
    dt_ = eqx.error_if(
        dt_,
        jnp.any(~jnp.isfinite(dt_) | (dt_ < zero)),
        "Density step size dt must be finite and non-negative.",
    )
    z = dt_ * rate_ / rho_
    m = jnp.sqrt(one + z * z)
    u = half * z / m
    exponent = m * (jnp.log1p(u) - jnp.log1p(-u))
    min_exponent = half * jnp.log(jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype))
    return rho_ * jnp.exp(jnp.maximum(exponent, min_exponent))


@final
class FourtakasDensityDiffusionPlan(AbstractSPHDensityDiffusionPlan):
    """Fourtakas (2019) arbitrary-gravity hydrostatic-corrected delta-SPH plan."""

    gravity: Array
    delta: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        gravity: ArrayLike,
        /,
        *,
        delta: float = 0.1,
        regularization: float = 0.01,
    ) -> None:
        gravity_host = np.asarray(gravity, dtype=np.float64)
        if gravity_host.ndim != 1 or gravity_host.shape[0] not in (1, 2, 3):
            raise ValueError("gravity must be a rank-1 vector of dimension 1, 2, or 3.")
        if not np.all(np.isfinite(gravity_host)):
            raise ValueError("gravity must contain finite values.")
        delta_ = float(delta)
        reg_ = float(regularization)
        if not isfinite(delta_) or delta_ < 0.0 or not isfinite(reg_) or reg_ <= 0.0:
            raise ValueError("Fourtakas density-diffusion parameters are invalid.")
        self.gravity = jnp.asarray(gravity_host)
        self.delta = delta_
        self.regularization = reg_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "fourtakas-hydrostatic-density-diffusion",
                "gravity": array_tree_fingerprint(gravity_host),
                "delta": delta_,
                "regularization": reg_,
            }
        )

    def evaluate(
        self,
        particles: ParticleDiscretization,
        density: ArrayLike,
        material: BarotropicMaterialProtocol,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        physical_pairs: ArrayLike,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        execution: ParticleExecutionPolicy,
        /,
        *,
        free_surface_weight: ArrayLike | None = None,
        kernel_gradient: ArrayLike | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> SPHDensityDiffusionResult:
        """Evaluate Fourtakas (2019) hydrostatic-corrected density diffusion."""
        return fourtakas_hydrostatic_density_diffusion(
            particles,
            density,
            material,
            self.gravity,
            pairs,
            geometry,
            physical_pairs,
            kernel,
            smoothing_length,
            execution,
            delta=self.delta,
            regularization=self.regularization,
            free_surface_weight=free_surface_weight,
            kernel_gradient=kernel_gradient,
            precision=precision,
        )


def fourtakas_hydrostatic_density_diffusion(
    particles: ParticleDiscretization,
    density: ArrayLike,
    material: BarotropicMaterialProtocol,
    gravity: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    execution: ParticleExecutionPolicy,
    /,
    *,
    delta: float = 0.1,
    regularization: float = 0.01,
    free_surface_weight: ArrayLike | None = None,
    kernel_gradient: ArrayLike | None = None,
    precision: ParticlePrecisionPolicy | None = None,
) -> SPHDensityDiffusionResult:
    """Fourtakas (2019) arbitrary-gravity hydrostatic-corrected delta-SPH rate.

    Replaces raw ``rho_j - rho_i`` with ``(rho_j - rho_i) - (rho_j^H - rho_i^H)``
    using exact pair-midpoint EOS inversion under arbitrary gravity ``g``.
    Requires zero extra neighbor passes, preserves exact volume-weighted
    conservation ``sum_i V_i * rate_i == 0``, and vanishes to machine precision
    for hydrostatic equilibrium under arbitrary tilted gravity vectors.
    """
    delta_ = float(delta)
    reg_ = float(regularization)
    if not isfinite(delta_) or delta_ < 0.0 or not isfinite(reg_) or reg_ <= 0.0:
        raise ValueError("Fourtakas density-diffusion parameters are invalid.")
    precision_ = ParticlePrecisionPolicy() if precision is None else precision
    density_ = precision_.evaluation(density)
    dtype = density_.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    gravity_ = jnp.asarray(gravity, dtype=dtype)
    if gravity_.shape != (particles.ambient_dimension,):
        raise ValueError("gravity must match particle ambient dimension.")
    h = jnp.asarray(smoothing_length, dtype=dtype)
    active = particles.active_mask
    rho_ref = _material_reference_density(material, dtype)
    safe_density = jnp.where(active, density_, rho_ref)
    masses = precision_.evaluation(particles.safe_masses)
    volume = jnp.where(active, masses / safe_density, zero)
    pressure = precision_.evaluation(material.pressure(safe_density))
    sound = precision_.evaluation(material.sound_speed(safe_density))
    p_ref = precision_.evaluation(material.pressure(rho_ref))

    left = pairs.left_indices
    right = pairs.right_indices
    valid = (
        pairs.valid
        & geometry.valid
        & jnp.asarray(physical_pairs, dtype=jnp.bool_)
        & active[left]
        & active[right]
    )
    displacement = precision_.evaluation(geometry.displacement)
    distance = precision_.evaluation(geometry.distance)
    grad_w = (
        precision_.evaluation(kernel.gradient(displacement, distance, h))
        if kernel_gradient is None
        else precision_.evaluation(kernel_gradient)
    )
    # Pair displacement is x_i - x_j, so hydrostatic head from i to j is -rho_0 * g . x_ij.
    dp_ji_hydro = -rho_ref * jnp.sum(gravity_[None, :] * displacement, axis=-1)
    p_mid = half * (pressure[left] + pressure[right])
    p_right_raw = p_mid + half * dp_ji_hydro
    p_left_raw = p_mid - half * dp_ji_hydro
    # Shift both hydrostatic endpoints upward together when tensile excursions would dip
    # below the pair's already-admissible pressure floor, preserving exact dp_ji_hydro,
    # pair antisymmetry, and zero drift in hydrostatic equilibrium.
    p_floor = jnp.minimum(jnp.minimum(pressure[left], pressure[right]), p_ref)
    p_shift = jnp.maximum(p_floor - jnp.minimum(p_left_raw, p_right_raw), zero)
    p_right_h = jnp.where(valid, p_right_raw + p_shift, p_ref)
    p_left_h = jnp.where(valid, p_left_raw + p_shift, p_ref)
    rho_diff_hydro = precision_.evaluation(
        material.density_from_pressure(p_right_h)
        - material.density_from_pressure(p_left_h)
    )
    dynamic_diff = (safe_density[right] - safe_density[left]) - rho_diff_hydro
    denom = distance * distance + jnp.asarray(reg_, dtype=dtype) * h * h
    psi = two * dynamic_diff[:, None] * (-displacement) / denom[:, None]
    pair_diffusion = jnp.sum(psi * grad_w, axis=-1)
    pair_scale = half * (sound[left] + sound[right]) * h
    taper = jnp.ones_like(pair_diffusion)
    if free_surface_weight is not None:
        fs_w = jnp.clip(jnp.asarray(free_surface_weight, dtype=dtype), zero, one)
        taper = (one - fs_w[left]) * (one - fs_w[right])
    coeff = jnp.asarray(delta_, dtype=dtype) * pair_scale * taper * pair_diffusion
    left_rate = volume[right] * coeff
    right_rate = -volume[left] * coeff
    rate = scatter_pair_sum(
        pairs,
        precision_.accumulation(left_rate),
        precision_.accumulation(right_rate),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    rate_out = precision_.output(rate)
    active_count = jnp.maximum(jnp.sum(active.astype(dtype)), one)
    mean_density = compensated_sum(jnp.where(active, safe_density, zero)) / active_count
    centered = jnp.where(active, safe_density - mean_density, zero)
    variance_rate = two * compensated_sum(centered * precision_.certification(rate_out))
    return SPHDensityDiffusionResult(
        rate=rate_out,
        variance_rate=variance_rate,
        positive_variance_defect=jnp.maximum(
            variance_rate, jnp.asarray(0.0, dtype=variance_rate.dtype)
        ),
        correction_successful=jnp.ones((particles.capacity,), dtype=jnp.bool_),
    )


@jax.custom_jvp
def _cardano_min_root(r: Array) -> Array:
    """Smallest root cos((arccos(r) + 2*pi)/3) of 4*y^3 - 3*y - r = 0 for r in [-1, 1]."""
    dtype = r.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    shift = jnp.asarray(2.0 * np.pi / 3.0, dtype=dtype)
    return jnp.cos(third * jnp.arccos(jnp.clip(r, -one, one)) + shift)


@_cardano_min_root.defjvp
def _cardano_min_root_jvp(
    primals: tuple[Array],
    tangents: tuple[Array],
) -> tuple[Array, Array]:
    (r,) = primals
    (dr,) = tangents
    y = _cardano_min_root(r)
    dtype = r.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    # Differentiating 4*y^3 - 3*y = r gives dy/dr = 1 / (3 * (4*y^2 - 1)), which is
    # smooth (1/9) at r = -1 (flat 3D free surface) and vanishes only at r = +1 where
    # lambda_1 = lambda_2 (yielding the exact symmetric Clarke subgradient).
    denom = three * (four * y * y - one)
    tol = jnp.asarray(100.0, dtype=dtype) * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    safe_denom = jnp.where(denom > tol, denom, one)
    deriv = jnp.where(denom > tol, one / safe_denom, zero)
    return y, deriv * dr


def _symmetric_min_eigenvalue(matrix: Array, dimension: int, /) -> Array:
    """Analytical AD-safe minimum eigenvalue of batched 1x1, 2x2, or 3x3 symmetric matrices."""
    dtype = matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    sym = half * (matrix + jnp.swapaxes(matrix, -1, -2))
    if dimension == 1:
        return sym[..., 0, 0]
    if dimension == 2:
        a = sym[..., 0, 0]
        b = sym[..., 0, 1]
        d = sym[..., 1, 1]
        half_tr = half * (a + d)
        diff = half * (a - d)
        disc = diff * diff + b * b
        positive = disc > zero
        rad = jnp.where(positive, jnp.sqrt(jnp.where(positive, disc, one)), zero)
        return half_tr - rad
    if dimension == 3:
        third = jnp.asarray(1.0 / 3.0, dtype=dtype)
        sixth = jnp.asarray(1.0 / 6.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        q = third * (sym[..., 0, 0] + sym[..., 1, 1] + sym[..., 2, 2])
        eye = jnp.eye(3, dtype=dtype)[None, :, :]
        dev = sym - q[..., None, None] * eye
        p2 = sixth * jnp.sum(dev * dev, axis=(-2, -1))
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        scale_sq = jnp.maximum(q * q, one)
        non_iso = p2 > jnp.asarray(100.0, dtype=dtype) * (eps * eps) * scale_sq
        p = jnp.where(non_iso, jnp.sqrt(jnp.where(non_iso, p2, one)), one)
        b_mat = jnp.where(non_iso[..., None, None], dev / p[..., None, None], zero)
        det_b = (
            b_mat[..., 0, 0]
            * (b_mat[..., 1, 1] * b_mat[..., 2, 2] - b_mat[..., 1, 2] * b_mat[..., 2, 1])
            - b_mat[..., 0, 1]
            * (b_mat[..., 1, 0] * b_mat[..., 2, 2] - b_mat[..., 1, 2] * b_mat[..., 2, 0])
            + b_mat[..., 0, 2]
            * (b_mat[..., 1, 0] * b_mat[..., 2, 1] - b_mat[..., 1, 1] * b_mat[..., 2, 0])
        )
        root = _cardano_min_root(half * det_b)
        return jnp.where(non_iso, q + two * p * root, q)
    raise ValueError("Symmetric minimum eigenvalue supports dimensions 1, 2, and 3.")


@final
class MarroneUmbrellaFreeSurfaceState(StrictModule):
    """Marrone (2010) umbrella-scan free-surface state with hysteresis evidence."""

    free_surface: FreeSurfaceState
    min_eigenvalue: Array
    umbrella_intrusion: Array
    raw_score: Array
    hard_mask: Array
    smooth_weight: Array
    normal: Array
    correction_matrix: Array


@final
class MarroneUmbrellaFreeSurfacePlan(StrictModule, NonTrainableState):
    """Marrone (2010) umbrella-cone free-surface detector with temporal hysteresis."""

    correction: SPHFirstOrderGradientCorrectionPlan
    interior_eigenvalue_threshold: float = eqx.field(static=True)
    splash_eigenvalue_threshold: float = eqx.field(static=True)
    umbrella_angle: float = eqx.field(static=True)
    scan_radius_factor: float = eqx.field(static=True)
    hysteresis_enter: float = eqx.field(static=True)
    hysteresis_exit: float = eqx.field(static=True)
    smooth_sharpness: float = eqx.field(static=True)
    temporal_smoothing: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        interior_eigenvalue_threshold: float = 0.75,
        splash_eigenvalue_threshold: float = 0.20,
        umbrella_angle: float = float(np.pi / 4.0),
        scan_radius_factor: float = 1.0,
        hysteresis_enter: float = 0.65,
        hysteresis_exit: float = 0.35,
        smooth_sharpness: float = 20.0,
        temporal_smoothing: float = 0.0,
        correction: SPHFirstOrderGradientCorrectionPlan | None = None,
    ) -> None:
        interior_eig = float(interior_eigenvalue_threshold)
        splash_eig = float(splash_eigenvalue_threshold)
        angle = float(umbrella_angle)
        scan_factor = float(scan_radius_factor)
        enter = float(hysteresis_enter)
        exit_ = float(hysteresis_exit)
        sharpness = float(smooth_sharpness)
        temporal = float(temporal_smoothing)
        if (
            not isfinite(interior_eig)
            or not isfinite(splash_eig)
            or not (0.0 < splash_eig < interior_eig < 1.5)
        ):
            raise ValueError(
                "Eigenvalue thresholds must satisfy 0 < splash < interior < 1.5."
            )
        if not isfinite(angle) or not (0.0 < angle < 0.5 * np.pi):
            raise ValueError("umbrella_angle must be finite and in (0, pi/2).")
        if not isfinite(scan_factor) or scan_factor <= 0.0:
            raise ValueError("scan_radius_factor must be finite and positive.")
        if not isfinite(enter) or not isfinite(exit_) or not (0.0 < exit_ < enter < 1.0):
            raise ValueError(
                "Hysteresis thresholds must satisfy 0 < hysteresis_exit < hysteresis_enter < 1."
            )
        if not isfinite(sharpness) or sharpness <= 0.0:
            raise ValueError("smooth_sharpness must be finite and positive.")
        if not isfinite(temporal) or not (0.0 <= temporal < 1.0):
            raise ValueError("temporal_smoothing must be finite and in [0, 1).")
        corr = (
            SPHFirstOrderGradientCorrectionPlan(regularization_mode="cubic-ridge")
            if correction is None
            else correction
        )
        if not isinstance(corr, SPHFirstOrderGradientCorrectionPlan):
            raise TypeError(
                "correction must be an SPHFirstOrderGradientCorrectionPlan or None."
            )
        self.correction = corr
        self.interior_eigenvalue_threshold = interior_eig
        self.splash_eigenvalue_threshold = splash_eig
        self.umbrella_angle = angle
        self.scan_radius_factor = scan_factor
        self.hysteresis_enter = enter
        self.hysteresis_exit = exit_
        self.smooth_sharpness = sharpness
        self.temporal_smoothing = temporal
        self.plan_id = canonical_fingerprint(
            {
                "kind": "marrone-umbrella-free-surface",
                "correction": corr.plan_id,
                "interior_eigenvalue_threshold": interior_eig,
                "splash_eigenvalue_threshold": splash_eig,
                "umbrella_angle": angle,
                "scan_radius_factor": scan_factor,
                "hysteresis_enter": enter,
                "hysteresis_exit": exit_,
                "smooth_sharpness": sharpness,
                "temporal_smoothing": temporal,
            }
        )

    def detect(
        self,
        particles: ParticleDiscretization,
        density: ArrayLike,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        physical_pairs: ArrayLike,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        execution: ParticleExecutionPolicy,
        /,
        *,
        previous_mask: ArrayLike | None = None,
        previous_weight: ArrayLike | None = None,
    ) -> MarroneUmbrellaFreeSurfaceState:
        """Detect free-surface particles with optional temporal hysteresis state."""
        return detect_marrone_umbrella_free_surface(
            self,
            particles,
            density,
            pairs,
            geometry,
            physical_pairs,
            kernel,
            smoothing_length,
            execution,
            previous_mask=previous_mask,
            previous_weight=previous_weight,
        )


def _umbrella_pair_intrusion(
    neighbor_offset: Array,
    distance: Array,
    outward_normal: Array,
    scan_radius: Array,
    cos_angle: Array,
    /,
) -> Array:
    """Compute signed umbrella intrusion margin (>0 inside umbrella, <=0 outside)."""
    dtype = distance.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    in_reach = (distance > zero) & (distance < two * scan_radius)
    safe_dist = jnp.where(in_reach, distance, one)
    proj = jnp.sum(neighbor_offset * outward_normal, axis=-1) / safe_dist
    cone_margin = proj - cos_angle
    to_center = neighbor_offset - scan_radius * outward_normal
    dist_center_sq = jnp.sum(to_center * to_center, axis=-1)
    dist_center = jnp.where(
        dist_center_sq > zero,
        jnp.sqrt(jnp.where(dist_center_sq > zero, dist_center_sq, one)),
        zero,
    )
    sphere_margin = one - dist_center / scan_radius
    transition = two * scan_radius * cos_angle
    margin = jnp.where(distance <= transition, cone_margin, sphere_margin)
    return jnp.where(in_reach, margin, -one)


def detect_marrone_umbrella_free_surface(
    plan: MarroneUmbrellaFreeSurfacePlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
    *,
    previous_mask: ArrayLike | None = None,
    previous_weight: ArrayLike | None = None,
) -> MarroneUmbrellaFreeSurfaceState:
    """Run Marrone (2010) 2D/3D umbrella-cone free-surface detection with hysteresis."""
    if not isinstance(plan, MarroneUmbrellaFreeSurfacePlan):
        raise TypeError("plan must be a MarroneUmbrellaFreeSurfacePlan.")
    density_ = jnp.asarray(density)
    dtype = density_.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active = particles.active_mask
    safe_density = jnp.where(active, density_, one)
    volume = jnp.where(active, particles.safe_masses.astype(dtype) / safe_density, zero)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = (
        pairs.valid
        & geometry.valid
        & jnp.asarray(physical_pairs, dtype=jnp.bool_)
        & active[left]
        & active[right]
    )
    h = jnp.asarray(smoothing_length, dtype=dtype)
    weights = kernel.value(geometry.distance, h).astype(dtype)
    self_weight = kernel.value(zero, h).astype(dtype)
    completeness = volume * self_weight + scatter_pair_sum(
        pairs,
        volume[right] * weights,
        volume[left] * weights,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    gradient = kernel.gradient(geometry.displacement, geometry.distance, h).astype(dtype)
    correction = sph_first_order_correction(
        plan.correction,
        particles,
        safe_density,
        pairs,
        geometry,
        valid,
        kernel,
        smoothing_length,
        execution,
    )
    min_eig = _symmetric_min_eigenvalue(
        correction.moment_matrix, particles.ambient_dimension
    )
    raw_normal = scatter_pair_sum(
        pairs,
        -volume[right, None] * gradient,
        volume[left, None] * gradient,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    corrected_normal = contract("nij,nj->ni", correction.correction_matrix, raw_normal)
    mag_sq = jnp.sum(corrected_normal * corrected_normal, axis=-1)
    has_mag = mag_sq > zero
    magnitude = jnp.where(has_mag, jnp.sqrt(jnp.where(has_mag, mag_sq, one)), zero)
    unit_normal = jnp.where(
        has_mag[:, None],
        corrected_normal / jnp.where(has_mag, magnitude, one)[:, None],
        zero,
    )
    scan_radius = jnp.asarray(plan.scan_radius_factor, dtype=dtype) * h
    cos_angle = jnp.asarray(np.cos(plan.umbrella_angle), dtype=dtype)
    displacement = geometry.displacement.astype(dtype)
    distance = geometry.distance.astype(dtype)
    intrusion_left = _umbrella_pair_intrusion(
        -displacement, distance, unit_normal[left], scan_radius, cos_angle
    )
    intrusion_right = _umbrella_pair_intrusion(
        displacement, distance, unit_normal[right], scan_radius, cos_angle
    )
    max_intrusion = jnp.full((particles.capacity,), -one, dtype=dtype)
    max_intrusion = max_intrusion.at[left].max(jnp.where(valid, intrusion_left, -one))
    max_intrusion = max_intrusion.at[right].max(jnp.where(valid, intrusion_right, -one))

    # Also compute cone projection for FreeSurfaceState compatibility.
    direction = geometry.direction.astype(dtype)
    proj_left = jnp.sum((-direction) * unit_normal[left], axis=-1)
    proj_right = jnp.sum(direction * unit_normal[right], axis=-1)
    projections = jnp.full((particles.capacity,), -one, dtype=dtype)
    projections = projections.at[left].max(jnp.where(valid, proj_left, -one))
    projections = projections.at[right].max(jnp.where(valid, proj_right, -one))
    counts = jnp.zeros((particles.capacity,), dtype=jnp.int32)
    counts = counts.at[left].add(valid.astype(jnp.int32))
    counts = counts.at[right].add(valid.astype(jnp.int32))

    sharpness = jnp.asarray(plan.smooth_sharpness, dtype=dtype)
    splash_score = jax.nn.sigmoid(
        sharpness * (jnp.asarray(plan.splash_eigenvalue_threshold, dtype=dtype) - min_eig)
    )
    eigen_score = jax.nn.sigmoid(
        sharpness
        * (jnp.asarray(plan.interior_eigenvalue_threshold, dtype=dtype) - min_eig)
    )
    umbrella_empty_score = jax.nn.sigmoid(-sharpness * max_intrusion)
    combined = one - (one - splash_score) * (one - eigen_score * umbrella_empty_score)
    raw_score = jnp.where(active, combined, zero)

    enter = jnp.asarray(plan.hysteresis_enter, dtype=dtype)
    exit_ = jnp.asarray(plan.hysteresis_exit, dtype=dtype)
    if previous_mask is None:
        hard_mask = active & (raw_score >= enter)
        smooth_weight = raw_score
    else:
        prev_mask = jnp.asarray(previous_mask, dtype=jnp.bool_)
        if prev_mask.shape != (particles.capacity,):
            raise ValueError("previous_mask must match particle capacity.")
        hard_mask = active & jnp.where(
            prev_mask,
            raw_score >= exit_,
            raw_score >= enter,
        )
        threshold = jnp.where(prev_mask, exit_, enter)
        hysteresis_score = jax.nn.sigmoid(sharpness * (raw_score - threshold))
        if previous_weight is not None and plan.temporal_smoothing > 0.0:
            prev_w = jnp.asarray(previous_weight, dtype=dtype)
            if prev_w.shape != (particles.capacity,):
                raise ValueError("previous_weight must match particle capacity.")
            alpha = jnp.asarray(plan.temporal_smoothing, dtype=dtype)
            smooth_weight = jnp.where(
                active, (one - alpha) * hysteresis_score + alpha * prev_w, zero
            )
        else:
            smooth_weight = jnp.where(active, hysteresis_score, zero)

    ambiguous = active & (raw_score > exit_) & (raw_score < enter)
    free_surface = FreeSurfaceState(
        completeness=completeness,
        normal=unit_normal,
        normal_magnitude=magnitude,
        maximum_cone_projection=projections,
        neighbor_count=counts,
        hard_mask=hard_mask,
        smooth_weight=smooth_weight,
        ambiguous_mask=ambiguous,
    )
    return MarroneUmbrellaFreeSurfaceState(
        free_surface=free_surface,
        min_eigenvalue=min_eig,
        umbrella_intrusion=max_intrusion,
        raw_score=raw_score,
        hard_mask=hard_mask,
        smooth_weight=smooth_weight,
        normal=unit_normal,
        correction_matrix=correction.correction_matrix,
    )


@final
class WallBoundaryState(StrictModule, NonTrainableState):
    """Coupled wall-particle boundary configuration for WCSPH dynamics."""

    wall: PreparedWallParticles
    plan: AdamiWallBoundaryPlan
    neighborhood: PreparedBipartiteNeighborhood | None
    motion: PrescribedWallMotion
    gravity: Array | None
    torque_reference: Array | None
    non_newtonian_wall_shear: bool = eqx.field(static=True)
    minimum_wall_distance: float = eqx.field(static=True)
    state_id: str = eqx.field(static=True)

    def __init__(
        self,
        wall: PreparedWallParticles,
        plan: AdamiWallBoundaryPlan,
        /,
        *,
        neighborhood: PreparedBipartiteNeighborhood | None = None,
        motion: PrescribedWallMotion | None = None,
        gravity: ArrayLike | None = None,
        torque_reference: ArrayLike | None = None,
        non_newtonian_wall_shear: bool = True,
        minimum_wall_distance: float = 1e-6,
    ) -> None:
        if not isinstance(wall, PreparedWallParticles):
            raise TypeError("wall must be a PreparedWallParticles instance.")
        if not isinstance(plan, AdamiWallBoundaryPlan):
            raise TypeError("plan must be an AdamiWallBoundaryPlan instance.")
        if neighborhood is not None and not isinstance(
            neighborhood,
            (
                PreparedDenseBipartiteParticleNeighborhood,
                PreparedCellListBipartiteParticleNeighborhood,
            ),
        ):
            raise TypeError(
                "neighborhood must be a prepared bipartite particle neighborhood or None."
            )
        motion_ = PrescribedWallMotion.stationary() if motion is None else motion
        if not isinstance(motion_, PrescribedWallMotion):
            raise TypeError("motion must be a PrescribedWallMotion or None.")
        dim = wall.particles.ambient_dimension
        gravity_arr: Array | None = None
        gravity_fp: object = None
        if gravity is not None:
            g_host = np.asarray(gravity, dtype=np.float64)
            if g_host.shape != (dim,) or not np.all(np.isfinite(g_host)):
                raise ValueError(
                    "Wall gravity must be a finite vector matching wall dimension."
                )
            gravity_arr = jnp.asarray(g_host)
            gravity_fp = array_tree_fingerprint(g_host)
        ref_arr: Array | None = None
        ref_fp: object = None
        if torque_reference is not None:
            ref_host = np.asarray(torque_reference, dtype=np.float64)
            if ref_host.shape != (dim,) or not np.all(np.isfinite(ref_host)):
                raise ValueError(
                    "torque_reference must be a finite vector matching wall dimension."
                )
            ref_arr = jnp.asarray(ref_host)
            ref_fp = array_tree_fingerprint(ref_host)
        min_dist = float(minimum_wall_distance)
        if not isfinite(min_dist) or min_dist <= 0.0:
            raise ValueError("minimum_wall_distance must be finite and positive.")
        self.wall = wall
        self.plan = plan
        self.neighborhood = neighborhood
        self.motion = motion_
        self.gravity = gravity_arr
        self.torque_reference = ref_arr
        self.non_newtonian_wall_shear = bool(non_newtonian_wall_shear)
        self.minimum_wall_distance = min_dist
        self.state_id = canonical_fingerprint(
            {
                "kind": "wcsph-wall-boundary-state",
                "wall": wall.prepared_id,
                "plan": plan.plan_id,
                "motion": motion_.motion_id,
                "gravity": gravity_fp,
                "torque_reference": ref_fp,
                "non_newtonian_wall_shear": self.non_newtonian_wall_shear,
                "minimum_wall_distance": min_dist,
            }
        )


def _requires_mu_i_parameters(plan: AbstractSPHViscosityPlan | None, /) -> bool:
    return isinstance(
        plan,
        (
            HarmonicApparentViscosityPlan,
            DeviatoricStressDivergencePlan,
            ImplicitWeilerViscosityPlan,
        ),
    ) and isinstance(plan.law, MuILaw)


@final
class WeaklyCompressibleSPHMethodPlan(StrictModule, NonTrainableState):
    """First-order fixed-h weakly compressible SPH method."""

    kernel: AbstractSPHSmoothingKernel
    density: AbstractSPHDensityPlan
    physical_viscosity: AbstractSPHViscosityPlan | None
    artificial_viscosity: MonaghanArtificialViscosityPlan | None
    density_diffusion: AbstractSPHDensityDiffusionPlan | None
    free_surface_detection: (
        FreeSurfaceDetectionPlan | MarroneUmbrellaFreeSurfacePlan | None
    )
    free_surface_pressure: FreeSurfacePressurePlan | None
    free_surface_correction: FreeSurfaceOperatorCorrectionPlan | None
    smoothing_length: float = eqx.field(static=True)
    acoustic_cfl: float = eqx.field(static=True)
    force_cfl: float = eqx.field(static=True)
    viscous_cfl: float = eqx.field(static=True)
    key: DiscretizationKey
    method_id: str = eqx.field(static=True)
    mu_i_parameters: MuIParameters | None

    @checked
    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        /,
        *,
        density: AbstractSPHDensityPlan,
        physical_viscosity: AbstractSPHViscosityPlan | None = None,
        artificial_viscosity: MonaghanArtificialViscosityPlan | None = None,
        density_diffusion: AbstractSPHDensityDiffusionPlan | None = None,
        free_surface_detection: (
            FreeSurfaceDetectionPlan | MarroneUmbrellaFreeSurfacePlan | None
        ) = None,
        free_surface_pressure: FreeSurfacePressurePlan | None = None,
        free_surface_correction: FreeSurfaceOperatorCorrectionPlan | None = None,
        mu_i_parameters: MuIParameters | None = None,
        acoustic_cfl: float = 0.25,
        force_cfl: float = 0.25,
        viscous_cfl: float = 0.125,
        name: str = "weakly-compressible-sph",
        method_id: str | None = None,
    ) -> None:
        if physical_viscosity is not None and not isinstance(
            physical_viscosity, AbstractSPHViscosityPlan
        ):
            raise TypeError(
                "physical_viscosity must be an AbstractSPHViscosityPlan or None."
            )
        if artificial_viscosity is not None and not isinstance(
            artificial_viscosity, MonaghanArtificialViscosityPlan
        ):
            raise TypeError(
                "artificial_viscosity must be a MonaghanArtificialViscosityPlan or None."
            )
        if density_diffusion is not None and not isinstance(
            density_diffusion, AbstractSPHDensityDiffusionPlan
        ):
            raise TypeError(
                "density_diffusion must be an SPH density-diffusion plan or None."
            )
        if density_diffusion is not None and not isinstance(
            density, ContinuityDensityPlan
        ):
            raise ValueError("Density diffusion requires ContinuityDensityPlan.")
        if _requires_mu_i_parameters(physical_viscosity) and mu_i_parameters is None:
            raise ValueError(
                "WeaklyCompressibleSPHMethodPlan with MuILaw physical_viscosity "
                "requires mu_i_parameters."
            )
        if free_surface_detection is not None and not isinstance(
            free_surface_detection,
            (FreeSurfaceDetectionPlan, MarroneUmbrellaFreeSurfacePlan),
        ):
            raise TypeError(
                "free_surface_detection must be a FreeSurfaceDetectionPlan, "
                "MarroneUmbrellaFreeSurfacePlan, or None."
            )
        if free_surface_pressure is not None and free_surface_detection is None:
            raise ValueError("free_surface_pressure requires free_surface_detection.")
        smoothing = float(smoothing_length)
        coefficients = tuple(
            float(value) for value in (acoustic_cfl, force_cfl, viscous_cfl)
        )
        if not np.isfinite(smoothing) or smoothing <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        if any(not np.isfinite(value) or value <= 0.0 for value in coefficients):
            raise ValueError("WCSPH CFL coefficients must be finite and positive.")
        key = DiscretizationKey(
            name,
            DiscretizationRole.RESIDUAL,
            domain_labels=("material_point", "weakly_compressible_fluid"),
        )
        self.kernel = kernel
        self.density = density
        self.physical_viscosity = physical_viscosity
        self.artificial_viscosity = artificial_viscosity
        self.density_diffusion = density_diffusion
        self.free_surface_detection = free_surface_detection
        self.free_surface_pressure = free_surface_pressure
        self.free_surface_correction = free_surface_correction
        self.smoothing_length = smoothing
        self.acoustic_cfl, self.force_cfl, self.viscous_cfl = coefficients
        self.key = key
        self.mu_i_parameters = mu_i_parameters
        payload: dict[str, object] = {
            "kind": "weakly-compressible-sph-method-plan",
            "kernel": kernel.kernel_id,
            "smoothing_length": smoothing,
            "density": density.plan_id,
            "physical_viscosity": None
            if physical_viscosity is None
            else physical_viscosity.plan_id,
            "artificial_viscosity": None
            if artificial_viscosity is None
            else artificial_viscosity.plan_id,
            "density_diffusion": None
            if density_diffusion is None
            else density_diffusion.plan_id,
            "free_surface_detection": None
            if free_surface_detection is None
            else free_surface_detection.plan_id,
            "free_surface_pressure": None
            if free_surface_pressure is None
            else free_surface_pressure.plan_id,
            "acoustic_cfl": self.acoustic_cfl,
            "force_cfl": self.force_cfl,
            "viscous_cfl": self.viscous_cfl,
            "key": key.key_id,
        }
        if mu_i_parameters is not None:
            payload["has_mu_i_parameters"] = True
        self.method_id = resolved_identifier("method_id", method_id, payload)


@final
class WeaklyCompressibleSPHStepRestriction(StrictModule):
    acoustic: Array
    force: Array
    viscous: Array
    selected: Array


@final
class WeaklyCompressibleSPHDiagnostics(StrictModule):
    density_minimum: Array
    density_maximum: Array
    density_mean: Array
    reference_density_error: Array
    neighbor_count_minimum: Array
    neighbor_count_maximum: Array
    total_mass: Array
    linear_momentum: Array
    angular_momentum: Array
    kinetic_energy: Array
    internal_energy: Array
    total_energy: Array
    pressure_kinetic_power: Array
    internal_energy_rate: Array
    pressure_energy_balance_defect: Array
    viscous_power: Array
    viscous_dissipation_rate: Array
    viscous_positive_power_defect: Array
    artificial_viscosity_power: Array
    artificial_viscosity_dissipation: Array
    artificial_positive_power_defect: Array
    density_diffusion_energy_rate: Array
    density_variance_rate: Array
    net_artificial_force: Array
    free_surface_count: Array
    free_surface_ambiguity_count: Array
    external_force: Array
    external_power: Array
    total_energy_rate: Array
    net_pressure_force: Array
    net_viscous_force: Array
    net_viscous_torque: Array
    active_pairs: Array
    pair_count: Array
    maximum_cell_occupancy: Array
    neighborhood_successful: Array
    admissible: Array
    wall_interaction: WallInteractionResult | None = None
    net_wall_reaction_force: Array | None = None
    wall_torque: Array | None = None


@final
class _WeaklyCompressibleSPHEvaluation(StrictModule):
    position: Array
    velocity: Array
    density: Array
    pressure: Array
    neighborhood: ParticleNeighborhoodState
    geometry: ParticlePairGeometry
    physical_pairs: Array
    pressure_gradient: Array
    pressure_force: Array
    viscous: SPHViscousForceResult
    artificial: ArtificialViscosityResult
    density_diffusion: SPHDensityDiffusionResult | None
    free_surface: FreeSurfaceState | None
    external_acceleration: Array
    density_rate: Array | None
    wall_interaction: WallInteractionResult | None
    wall_fluid_force_extra: Array


def _zero_viscous_result(
    position: Array, pair_capacity: int, ambient_dimension: int, /
) -> SPHViscousForceResult:
    pair_shape = (pair_capacity,)
    return SPHViscousForceResult(
        force=jnp.zeros_like(position),
        pair_force=jnp.zeros(pair_shape + (ambient_dimension,), dtype=position.dtype),
        pair_power=jnp.zeros(pair_shape, dtype=position.dtype),
        dissipation_rate=jnp.zeros((), dtype=position.dtype),
        positive_power_defect=jnp.zeros((), dtype=position.dtype),
    )


def _evaluate_implicit_weiler_explicit_force(
    plan: ImplicitWeilerViscosityPlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    velocity: Array,
    density: Array,
    pressure: Array,
    physical_pairs: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    /,
    *,
    mu_i_parameters: MuIParameters | None = None,
) -> SPHViscousForceResult:
    """Evaluate exact Weiler viscous operator force -K(v) for explicit RHS evaluation."""
    dtype = velocity.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active = particles.active_mask
    masses = precision.evaluation(particles.safe_masses)
    active_count = jnp.maximum(jnp.sum(active.astype(dtype)), one)
    raw_scale = jnp.sum(jnp.where(active, masses, zero)) / active_count
    mass_scale = jax.lax.stop_gradient(jnp.where(raw_scale > zero, raw_scale, one))
    operator, rhs = plan.build_operator(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        one,
        kernel=kernel,
        smoothing_length=smoothing_length,
        physical_pairs=physical_pairs,
        pressure=pressure,
        mu_i_parameters=mu_i_parameters,
        execution=execution,
        precision=precision,
    )
    force = -mass_scale * (operator.mv(velocity) - rhs)
    force = jnp.where(active[:, None], force, zero)
    v_active = jnp.where(active[:, None], velocity, zero)
    dv = v_active[operator.left_indices] - v_active[operator.right_indices]
    proj = jnp.sum(dv * operator.pair_direction, axis=-1)
    pair_force = -jnp.where(
        operator.valid[:, None],
        (mass_scale * operator.pair_weight * proj)[:, None] * operator.pair_direction,
        zero,
    )
    pair_power = jnp.where(
        operator.valid,
        jnp.sum(dv * pair_force, axis=-1),
        zero,
    )
    pair_power_cert = precision.certification(pair_power)
    zero_cert = jnp.asarray(0.0, dtype=pair_power_cert.dtype)
    return SPHViscousForceResult(
        force=precision.output(force),
        pair_force=precision.output(pair_force),
        pair_power=pair_power_cert,
        dissipation_rate=-compensated_sum(pair_power_cert),
        positive_power_defect=compensated_sum(jnp.maximum(pair_power_cert, zero_cert)),
    )


def _evaluate_physical_viscosity(
    plan: AbstractSPHViscosityPlan | None,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    position: Array,
    velocity: Array,
    density: Array,
    pressure: Array,
    physical_pairs: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    /,
    *,
    wall_shear: NonNewtonianWallShearState | None = None,
    mu_i_parameters: MuIParameters | None = None,
) -> SPHViscousForceResult:
    if plan is None:
        return _zero_viscous_result(position, pairs.capacity, particles.ambient_dimension)
    if isinstance(plan, MorrisViscosityPlan):
        return sph_morris_viscous_force(
            particles.safe_masses,
            density,
            velocity,
            pairs,
            geometry,
            physical_pairs,
            kernel,
            smoothing_length,
            plan.kinematic_viscosity,
            plan.regularization,
            particle_count=particles.capacity,
            execution=execution,
            precision=precision,
        )
    if isinstance(plan, HarmonicApparentViscosityPlan):
        return plan.evaluate(
            particles,
            pairs,
            geometry,
            velocity,
            density,
            kernel=kernel,
            smoothing_length=smoothing_length,
            physical_pairs=physical_pairs,
            pressure=pressure,
            mu_i_parameters=mu_i_parameters,
            execution=execution,
            precision=precision,
        )
    if isinstance(plan, DeviatoricStressDivergencePlan):
        return plan.evaluate(
            particles,
            pairs,
            geometry,
            velocity,
            density,
            kernel=kernel,
            smoothing_length=smoothing_length,
            physical_pairs=physical_pairs,
            pressure=pressure,
            mu_i_parameters=mu_i_parameters,
            wall_shear=wall_shear,
            execution=execution,
            precision=precision,
        )
    if isinstance(plan, ImplicitWeilerViscosityPlan):
        return _evaluate_implicit_weiler_explicit_force(
            plan,
            particles,
            pairs,
            geometry,
            velocity,
            density,
            pressure,
            physical_pairs,
            kernel,
            smoothing_length,
            execution,
            precision,
            mu_i_parameters=mu_i_parameters,
        )
    raise TypeError(f"Unsupported SPH viscosity plan type: {type(plan).__name__}.")


def _apparent_viscosity_for_wall_shear(
    plan: HarmonicApparentViscosityPlan | DeviatoricStressDivergencePlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    velocity: Array,
    density: Array,
    pressure: Array,
    physical_pairs: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    /,
    *,
    mu_i_parameters: MuIParameters | None = None,
) -> Array:
    dtype = velocity.dtype
    kinematics = sph_velocity_gradient(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=smoothing_length,
        physical_pairs=physical_pairs,
        execution=execution,
        precision=precision,
    )
    if isinstance(plan, HarmonicApparentViscosityPlan):
        return plan.apparent_viscosity(
            kinematics.shear_rate,
            pressure=pressure,
            mu_i_parameters=mu_i_parameters,
        ).astype(dtype)
    mu = jnp.full((particles.capacity,), plan.solvent_viscosity_pa_s, dtype=dtype)
    if isinstance(plan.law, GeneralizedNewtonianLaw):
        mu_law = plan.law.viscosity(kinematics.shear_rate).viscosity_pa_s.astype(dtype)
        if plan.maximum_viscosity_pa_s is not None:
            cap = jnp.asarray(plan.maximum_viscosity_pa_s, dtype=dtype)
            finite = jnp.isfinite(mu_law)
            safe_mu = jnp.where(finite, mu_law, cap)
            mu_law = jnp.where(finite, jnp.minimum(safe_mu, cap), cap)
        mu = mu + mu_law
    elif isinstance(plan.law, MuILaw):
        if mu_i_parameters is None:
            raise ValueError("MuILaw wall shear requires mu_i_parameters.")
        mu_law = plan.law.evaluate(
            kinematics.shear_rate.astype(dtype),
            pressure.astype(dtype),
            mu_i_parameters,
        ).apparent_viscosity_pa_s.astype(dtype)
        if plan.maximum_viscosity_pa_s is not None:
            cap = jnp.asarray(plan.maximum_viscosity_pa_s, dtype=dtype)
            finite = jnp.isfinite(mu_law)
            safe_mu = jnp.where(finite, mu_law, cap)
            mu_law = jnp.where(finite, jnp.minimum(safe_mu, cap), cap)
        mu = mu + mu_law
    return mu


def _compute_non_newtonian_wall_shear(
    wall_boundary: WallBoundaryState,
    viscosity_plan: HarmonicApparentViscosityPlan | DeviatoricStressDivergencePlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    relation_state: BipartiteNeighborhoodState,
    position: Array,
    velocity: Array,
    safe_density: Array,
    pressure: Array,
    physical_pairs: Array,
    wall_x: Array,
    wall_v: Array,
    wall_normals: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    box: ParticleBox | None,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    /,
    *,
    mu_i_parameters: MuIParameters | None = None,
) -> tuple[NonNewtonianWallShearState, Array, Array]:
    dtype = position.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    support_radius = kernel.support_factor * float(smoothing_length)
    radius = jnp.asarray(support_radius, dtype=dtype)
    relation = relation_state.relation
    target = relation.target_indices
    source = relation.source_indices
    displacement = position[target] - wall_x[source]
    if box is not None:
        displacement = box.minimum_image(displacement)
    dist_sq = jnp.sum(displacement * displacement, axis=-1)
    distance = jnp.where(
        dist_sq > zero,
        jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
        zero,
    )
    pair_ok = (
        jnp.asarray(relation_state.successful, dtype=jnp.bool_)
        & relation.valid
        & (distance < radius)
    )
    weights = jnp.where(pair_ok, kernel.value(distance, smoothing_length), zero)
    w_sum = jnp.zeros((particles.capacity,), dtype=dtype).at[target].add(weights)
    safe_w_sum = jnp.where(w_sum > zero, w_sum, one)
    min_dist = (
        jnp.full((particles.capacity,), radius, dtype=dtype)
        .at[target]
        .min(jnp.where(pair_ok, distance, radius))
    )
    avg_normal = (
        jnp.zeros_like(position).at[target].add(weights[:, None] * wall_normals[source])
    )
    avg_wall_vel = (
        jnp.zeros_like(position).at[target].add(weights[:, None] * wall_v[source])
        / safe_w_sum[:, None]
    )
    mu = _apparent_viscosity_for_wall_shear(
        viscosity_plan,
        particles,
        pairs,
        geometry,
        velocity,
        safe_density,
        pressure,
        physical_pairs,
        kernel,
        smoothing_length,
        execution,
        precision,
        mu_i_parameters=mu_i_parameters,
    )
    dist_f = jnp.where(w_sum > zero, min_dist, radius)
    shear_state = NonNewtonianWallShearState(
        dist_f,
        avg_normal,
        avg_wall_vel,
        velocity,
        mu,
        support_radius=support_radius,
        minimum_distance=wall_boundary.minimum_wall_distance,
    )
    # Match _sph_operators._wall_shear_contribution and scatter exact opposite reaction.
    normal_norm_sq = jnp.sum(avg_normal * avg_normal, axis=-1)
    normal_valid = normal_norm_sq > zero
    unit_normal = jnp.where(
        normal_valid[:, None],
        avg_normal / jnp.sqrt(jnp.where(normal_valid, normal_norm_sq, one))[:, None],
        zero,
    )
    rel_vel = velocity - avg_wall_vel
    tangential = rel_vel - jnp.sum(rel_vel * unit_normal, axis=-1)[:, None] * unit_normal
    active = particles.active_mask
    inside = active & normal_valid & (dist_f < radius)
    q = jnp.clip(dist_f / radius, zero, one)
    taper = (one - q) ** 2 * (one + two * q)
    eff_dist = jnp.maximum(
        dist_f, jnp.asarray(wall_boundary.minimum_wall_distance, dtype=dtype)
    )
    masses = precision.evaluation(particles.safe_masses)
    volume = jnp.where(active, masses / safe_density, zero)
    coeff = jnp.where(inside, volume * mu * taper / (eff_dist * radius), zero)
    fluid_shear_force = -coeff[:, None] * tangential
    pair_fraction = jnp.where(pair_ok, weights / safe_w_sum[target], zero)
    wall_shear_reaction = (
        jnp.zeros_like(wall_x)
        .at[source]
        .add(-pair_fraction[:, None] * fluid_shear_force[target])
    )
    return shear_state, fluid_shear_force, wall_shear_reaction


def _evaluate_density_diffusion(
    plan: AbstractSPHDensityDiffusionPlan,
    particles: ParticleDiscretization,
    density: Array,
    sound_speed: Array,
    material: BarotropicMaterialProtocol,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    free_surface_weight: Array | None,
    /,
) -> SPHDensityDiffusionResult:
    if isinstance(plan, FourtakasDensityDiffusionPlan):
        return plan.evaluate(
            particles,
            density,
            material,
            pairs,
            geometry,
            physical_pairs,
            kernel,
            smoothing_length,
            execution,
            free_surface_weight=free_surface_weight,
            precision=precision,
        )
    return sph_density_diffusion_rate(
        plan,
        particles,
        density,
        sound_speed,
        pairs,
        geometry,
        physical_pairs,
        kernel,
        smoothing_length,
        execution,
        free_surface_weight=free_surface_weight,
    )


def _evaluate_free_surface_detection(
    plan: FreeSurfaceDetectionPlan | MarroneUmbrellaFreeSurfacePlan,
    particles: ParticleDiscretization,
    density: Array,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
) -> FreeSurfaceState:
    if isinstance(plan, MarroneUmbrellaFreeSurfacePlan):
        return plan.detect(
            particles,
            density,
            pairs,
            geometry,
            physical_pairs,
            kernel,
            smoothing_length,
            execution,
        ).free_surface
    return detect_free_surface(
        plan,
        particles,
        density,
        pairs,
        geometry,
        physical_pairs,
        kernel,
        smoothing_length,
        execution,
    )


def _capped_viscosity_bound(
    value: Array, cap_value: float | None, dtype: DTypeLike, /
) -> Array:
    result = value.astype(dtype)
    if cap_value is None:
        return result
    cap = jnp.asarray(cap_value, dtype=dtype)
    finite = jnp.isfinite(result)
    safe = jnp.where(finite, result, cap)
    return jnp.where(finite, jnp.minimum(safe, cap), cap)


def _viscous_step_limit(
    plan: AbstractSPHViscosityPlan | None,
    smoothing_length: float,
    viscous_cfl: float,
    minimum_density: Array,
    dtype: DTypeLike,
    /,
    *,
    implicit_viscosity_split: bool = False,
) -> Array:
    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    if plan is None:
        return inf_val
    if isinstance(plan, ImplicitWeilerViscosityPlan):
        if implicit_viscosity_split:
            return inf_val
        if plan.dynamic_viscosity is not None:
            mu_max = jnp.asarray(plan.dynamic_viscosity, dtype=dtype)
        elif isinstance(plan.law, GeneralizedNewtonianLaw):
            mu_max = _capped_viscosity_bound(
                plan.law.maximum_apparent_viscosity(), plan.maximum_viscosity_pa_s, dtype
            )
        elif plan.maximum_viscosity_pa_s is not None:
            mu_max = jnp.asarray(plan.maximum_viscosity_pa_s, dtype=dtype)
        elif isinstance(plan.law, MuILaw):
            mu_max = inf_val
        else:
            return inf_val
        positive = mu_max > zero
        return jnp.where(
            positive,
            jnp.asarray(viscous_cfl, dtype=dtype)
            * minimum_density.astype(dtype)
            * jnp.asarray(smoothing_length**2, dtype=dtype)
            / jnp.where(positive, mu_max, one),
            inf_val,
        )
    if isinstance(plan, MorrisViscosityPlan):
        viscosity = jnp.asarray(plan.kinematic_viscosity, dtype=dtype)
        positive = viscosity > zero
        return jnp.where(
            positive,
            jnp.asarray(viscous_cfl * smoothing_length**2, dtype=dtype)
            / jnp.where(positive, viscosity, one),
            inf_val,
        )
    if isinstance(plan, HarmonicApparentViscosityPlan):
        return plan.explicit_viscous_step_limit(smoothing_length, minimum_density).astype(
            dtype
        )
    if isinstance(plan, DeviatoricStressDivergencePlan):
        mu_max = jnp.asarray(plan.solvent_viscosity_pa_s, dtype=dtype)
        if isinstance(plan.law, GeneralizedNewtonianLaw):
            law_mu = _capped_viscosity_bound(
                plan.law.maximum_apparent_viscosity(), plan.maximum_viscosity_pa_s, dtype
            )
            mu_max = mu_max + law_mu
        elif isinstance(plan.law, MuILaw) and plan.maximum_viscosity_pa_s is not None:
            mu_max = mu_max + jnp.asarray(plan.maximum_viscosity_pa_s, dtype=dtype)
        positive = mu_max > zero
        return jnp.where(
            positive,
            jnp.asarray(viscous_cfl, dtype=dtype)
            * minimum_density.astype(dtype)
            * jnp.asarray(smoothing_length**2, dtype=dtype)
            / jnp.where(positive, mu_max, one),
            inf_val,
        )
    return inf_val


def _resolve_wall_boundary_arg(
    particles: ParticleDiscretization,
    wall_boundary: WallBoundaryState | None,
    wall: PreparedWallParticles | None,
    wall_plan: AdamiWallBoundaryPlan | None,
    /,
) -> tuple[WallBoundaryState | None, PreparedBipartiteNeighborhood | None]:
    if wall_boundary is not None and (wall is not None or wall_plan is not None):
        raise ValueError("Supply either wall_boundary or (wall, wall_plan), not both.")
    if (wall is None) != (wall_plan is None):
        raise ValueError("wall and wall_plan must be provided together.")
    resolved = wall_boundary
    if wall is not None and wall_plan is not None:
        resolved = WallBoundaryState(wall, wall_plan)
    if resolved is None:
        return None, None
    if not isinstance(resolved, WallBoundaryState):
        raise TypeError("wall_boundary must be a WallBoundaryState or None.")
    if resolved.wall.particles.ambient_dimension != particles.ambient_dimension:
        raise ValueError("Wall particle dimension does not match fluid support.")
    if resolved.neighborhood is not None:
        return resolved, resolved.neighborhood
    pair_cap = max(particles.capacity * resolved.wall.particles.capacity, 1)
    auto_neighborhood = DenseBipartiteParticleNeighborhoodPlan(pair_cap).prepare(
        particles,
        resolved.wall.particles,
        target_population_id="fluid",
        source_population_id="wall",
    )
    return resolved, auto_neighborhood


@final
class PreparedWeaklyCompressibleSPHDynamics(StrictModule, NonTrainableState):
    """Prepared first-order WCSPH drift with complete balance evidence."""

    particles: ParticleDiscretization
    neighborhood: AbstractPreparedParticleNeighborhood
    method: WeaklyCompressibleSPHMethodPlan
    material: BarotropicMaterialProtocol
    external_acceleration: ExternalParticleAcceleration | None
    external_acceleration_id: str | None = eqx.field(static=True)
    execution: ParticleExecutionPolicy
    precision: ParticlePrecisionPolicy
    state_layout: WeaklyCompressibleSPHStateLayout
    key: DiscretizationKey
    preparation: PreparationReport
    prepared_id: str = eqx.field(static=True)
    wall_boundary: WallBoundaryState | None
    wall_neighborhood: PreparedBipartiteNeighborhood | None

    @checked
    def __init__(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        method: WeaklyCompressibleSPHMethodPlan,
        material: BarotropicMaterialProtocol,
        /,
        *,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
        external_acceleration: ExternalParticleAcceleration | None = None,
        external_acceleration_id: str | None = None,
        wall_boundary: WallBoundaryState | None = None,
        wall: PreparedWallParticles | None = None,
        wall_plan: AdamiWallBoundaryPlan | None = None,
    ) -> None:
        if neighborhood.particle_discretization_id != particles.prepared_id:
            raise ValueError(
                "Particle neighborhood was prepared for a different support."
            )
        if method.kernel.dimension != particles.ambient_dimension:
            raise ValueError("SPH kernel dimension does not match particle support.")
        if external_acceleration is not None and not callable(external_acceleration):
            raise TypeError("external_acceleration must be callable or None.")
        if external_acceleration is None and external_acceleration_id is not None:
            raise ValueError("external_acceleration_id requires external acceleration.")
        if external_acceleration is not None and not external_acceleration_id:
            raise ValueError("External acceleration requires a stable non-empty ID.")
        resolved_wall, resolved_wall_neighborhood = _resolve_wall_boundary_arg(
            particles, wall_boundary, wall, wall_plan
        )
        if (
            resolved_wall is not None
            and resolved_wall.non_newtonian_wall_shear
            and resolved_wall.plan.slip == "no-slip"
            and resolved_wall.plan.kinematic_viscosity > 0.0
            and isinstance(
                method.physical_viscosity,
                (HarmonicApparentViscosityPlan, DeviatoricStressDivergencePlan),
            )
        ):
            raise ValueError(
                "AdamiWallBoundaryPlan.kinematic_viscosity must be 0.0 when "
                "non_newtonian_wall_shear=True with non-Newtonian physical viscosity "
                "to avoid double-counting wall viscous shear; set "
                "non_newtonian_wall_shear=False or kinematic_viscosity=0.0."
            )
        execution_ = (
            ParticleExecutionPolicy(realization=neighborhood.backend)
            if execution is None
            else execution
        )
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        if execution_.realization != neighborhood.backend:
            raise ValueError(
                "Particle execution realization does not match the prepared neighborhood backend."
            )
        state_layout = WeaklyCompressibleSPHStateLayout(
            particles, density_evolved=method.density.density_evolved
        )
        preparation = PreparationReport(
            capabilities=(
                DiscretizationCapability.DIFFERENTIABLE_GEOMETRY,
                DiscretizationCapability.MATRIX_FREE,
            ),
            diagnostics=(
                "fixed smoothing length",
                "first-order weakly compressible SPH",
                "one neighborhood build per drift evaluation",
                "pairwise pressure and viscosity exchange",
                "branchwise fixed-capacity neighborhood decisions",
            ),
            resource_counts={
                "particle_capacity": particles.capacity,
                "active_particles": particles.active_count,
                "pair_capacity": neighborhood.pair_capacity,
                "state_width": state_layout.width,
                "ambient_dimension": particles.ambient_dimension,
            },
        )
        self.particles = particles
        self.neighborhood = neighborhood
        self.method = method
        self.material = material
        self.external_acceleration = external_acceleration
        self.external_acceleration_id = external_acceleration_id
        self.execution = execution_
        self.precision = precision_
        self.state_layout = state_layout
        self.key = method.key
        self.preparation = preparation
        self.wall_boundary = resolved_wall
        self.wall_neighborhood = resolved_wall_neighborhood
        fingerprint_payload: dict[str, object] = {
            "kind": "prepared-weakly-compressible-sph-dynamics",
            "particles": particles.prepared_id,
            "neighborhood": neighborhood.prepared_id,
            "method": method.method_id,
            "material": material.material_id,
            "external_acceleration": external_acceleration_id,
            "execution": execution_.policy_id,
            "precision": precision_.policy_id,
            "state_layout": state_layout.layout_id,
            "preparation": preparation.report_id,
        }
        if resolved_wall is not None:
            fingerprint_payload["wall_boundary"] = resolved_wall.state_id
        self.prepared_id = canonical_fingerprint(fingerprint_payload)

    @property
    def precision_evidence(self) -> PrecisionEvidenceEnvelope:
        return self.precision.evidence()

    @property
    def resource_evidence_id(self) -> str:
        return self.preparation.report_id

    def _physical_pair_mask(self, geometry: ParticlePairGeometry, /) -> Array:
        support = self.method.kernel.support_radius(self.method.smoothing_length)
        return geometry.valid & (geometry.distance < support)

    def _summation_density(
        self,
        neighborhood: ParticleNeighborhoodState,
        geometry: ParticlePairGeometry,
        physical_pairs: Array,
        /,
    ) -> Array:
        return sph_summation_density(
            self.particles.safe_masses,
            self.particles.active_mask,
            neighborhood.pair_relation,
            geometry,
            physical_pairs,
            self.method.kernel,
            self.method.smoothing_length,
            particle_count=self.particles.capacity,
            execution=self.execution,
            precision=self.precision,
        )

    def _external_acceleration(
        self,
        time: ArrayLike,
        position: Array,
        velocity: Array,
        density: Array,
        args: object,
        /,
    ) -> Array:
        if self.external_acceleration is None:
            return jnp.zeros_like(position)
        acceleration = self.precision.evaluation(
            self.external_acceleration(
                jnp.asarray(time), position, velocity, density, args
            )
        )
        if acceleration.shape != position.shape:
            raise ValueError("external_acceleration must match particle position shape.")
        active = self.particles.active_mask[:, None]
        acceleration = eqx.error_if(
            acceleration,
            jnp.any(jnp.where(active, ~jnp.isfinite(acceleration), False)),
            "Active external particle accelerations must be finite.",
        )
        return jnp.where(active, acceleration, 0.0)

    def _evaluate_wall(
        self,
        time: ArrayLike,
        position: Array,
        velocity: Array,
        safe_density: Array,
        pressure: Array,
        external: Array,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        physical_pairs: Array,
        args: object,
        /,
    ) -> tuple[
        WallInteractionResult | None,
        NonNewtonianWallShearState | None,
        Array,
    ]:
        if self.wall_boundary is None or self.wall_neighborhood is None:
            return None, None, jnp.zeros_like(position)
        wb = self.wall_boundary
        time_ = jnp.asarray(time, dtype=position.dtype)
        wall_x = wb.motion.position(time_, wb.wall.positions, args)
        wall_v = wb.motion.velocity(time_, wb.wall.positions, args)
        wall_n = wb.motion.normal(time_, wb.wall.normals.astype(position.dtype), args)
        wall_rel = self.wall_neighborhood.build(position, wall_x)
        wall_box = (
            self.neighborhood.box
            if isinstance(self.neighborhood.box, ParticleBox)
            else None
        )
        gravity: Array | None = wb.gravity
        if gravity is None and self.external_acceleration is not None:
            active_f = self.particles.active_mask.astype(position.dtype)
            active_n = jnp.maximum(
                jnp.sum(active_f), jnp.asarray(1.0, dtype=position.dtype)
            )
            gravity = jnp.sum(external * active_f[:, None], axis=0) / active_n
        base_wall = evaluate_wall_interaction(
            wb.plan,
            wb.wall,
            wall_rel,
            position,
            velocity,
            safe_density,
            pressure,
            self.precision.evaluation(self.particles.safe_masses),
            self.method.kernel,
            self.method.smoothing_length,
            time=time_,
            args=args,
            motion=wb.motion,
            gravity=gravity,
            box=wall_box,
        )
        visc = self.method.physical_viscosity
        if (
            wb.non_newtonian_wall_shear
            and wb.plan.slip == "no-slip"
            and isinstance(
                visc, (HarmonicApparentViscosityPlan, DeviatoricStressDivergencePlan)
            )
        ):
            shear_state, fluid_shear, wall_shear_react = (
                _compute_non_newtonian_wall_shear(
                    wb,
                    visc,
                    self.particles,
                    pairs,
                    geometry,
                    wall_rel,
                    position,
                    velocity,
                    safe_density,
                    pressure,
                    physical_pairs,
                    wall_x,
                    wall_v,
                    wall_n,
                    self.method.kernel,
                    self.method.smoothing_length,
                    wall_box,
                    self.execution,
                    self.precision,
                    mu_i_parameters=self.method.mu_i_parameters,
                )
            )
            total_fluid_force = base_wall.fluid_force + fluid_shear
            total_wall_reaction = base_wall.wall_reaction + wall_shear_react
            ledger = ParticleInteractionLedger.from_forces(
                total_fluid_force,
                total_wall_reaction,
                velocity,
                wall_v,
                base_wall.ledger.pair_count,
            )
            combined_wall = WallInteractionResult(
                fluid_force=total_fluid_force,
                wall_reaction=total_wall_reaction,
                wall_pressure=base_wall.wall_pressure,
                wall_density=base_wall.wall_density,
                wall_velocity=base_wall.wall_velocity,
                support_denominator=base_wall.support_denominator,
                ledger=ledger,
                successful=base_wall.successful
                & jnp.all(jnp.isfinite(total_fluid_force))
                & jnp.all(jnp.isfinite(total_wall_reaction)),
                wall_position=base_wall.wall_position,
            )
            if isinstance(visc, DeviatoricStressDivergencePlan):
                return combined_wall, shear_state, base_wall.fluid_force
            return combined_wall, None, total_fluid_force
        return base_wall, None, base_wall.fluid_force

    def initialize_state(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        density: ArrayLike | None = None,
        /,
    ) -> Array:
        position_ = self.state_layout._vector("position", position)
        velocity_ = self.state_layout._vector("velocity", velocity)
        if self.method.density.density_evolved and density is None:
            neighborhood = self.neighborhood.build(position_)
            position_ = neighborhood.require_success(position_)
            geometry = particle_pair_geometry(
                position_, neighborhood.pair_relation, box=self.neighborhood.box
            )
            density = self._summation_density(
                neighborhood,
                geometry,
                self._physical_pair_mask(geometry),
            )
        state = self.state_layout.pack(position_, velocity_, density)
        if self.method.density.density_evolved:
            density_ = self.state_layout.density(state)
            density_ = eqx.error_if(
                density_,
                jnp.any(
                    jnp.where(
                        self.particles.active_mask,
                        ~self.material.admissible(density_),
                        False,
                    )
                ),
                "Initial WCSPH density is not material-admissible.",
            )
        return state

    def _evaluate(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
    ) -> _WeaklyCompressibleSPHEvaluation:
        state_ = self.state_layout.validate(state)
        position, velocity, state_density = self.state_layout.unpack(state_)
        neighborhood = self.neighborhood.build(position)
        position = neighborhood.require_success(position)
        geometry = particle_pair_geometry(
            position, neighborhood.pair_relation, box=self.neighborhood.box
        )
        physical_pairs = self._physical_pair_mask(geometry)
        density = (
            self._summation_density(neighborhood, geometry, physical_pairs)
            if state_density is None
            else self.precision.evaluation(state_density)
        )
        density = eqx.error_if(
            density,
            jnp.any(
                jnp.where(
                    self.particles.active_mask,
                    ~self.material.admissible(density),
                    False,
                )
            ),
            "WCSPH density is not material-admissible.",
        )
        safe_density = jnp.where(
            self.particles.active_mask,
            density,
            _material_reference_density(self.material, density.dtype),
        )
        pressure = self.precision.evaluation(self.material.pressure(safe_density))
        pressure = jnp.where(self.particles.active_mask, pressure, 0.0)
        surface = None
        if self.method.free_surface_detection is not None:
            surface = _evaluate_free_surface_detection(
                self.method.free_surface_detection,
                self.particles,
                density,
                neighborhood.pair_relation,
                geometry,
                physical_pairs,
                self.method.kernel,
                self.method.smoothing_length,
                self.execution,
            )
            if self.method.free_surface_correction is not None:
                pressure = self.method.free_surface_correction.normalize(
                    pressure, surface
                )
            if self.method.free_surface_pressure is not None:
                pressure = self.method.free_surface_pressure.apply(pressure, surface)
        external = self._external_acceleration(time, position, velocity, density, args)
        wall_result, wall_shear, wall_fluid_extra = self._evaluate_wall(
            time,
            position,
            velocity,
            safe_density,
            pressure,
            external,
            neighborhood.pair_relation,
            geometry,
            physical_pairs,
            args,
        )
        pressure_gradient = sph_symmetric_pressure_gradient(
            self.particles.safe_masses,
            density,
            pressure,
            neighborhood.pair_relation,
            geometry,
            physical_pairs,
            self.method.kernel,
            self.method.smoothing_length,
            particle_count=self.particles.capacity,
            execution=self.execution,
            precision=self.precision,
        )
        viscous = _evaluate_physical_viscosity(
            self.method.physical_viscosity,
            self.particles,
            neighborhood.pair_relation,
            geometry,
            position,
            velocity,
            density,
            pressure,
            physical_pairs,
            self.method.kernel,
            self.method.smoothing_length,
            self.execution,
            self.precision,
            wall_shear=wall_shear,
            mu_i_parameters=self.method.mu_i_parameters,
        )
        sound_speed = self.material.sound_speed(density)
        pair_shape = (neighborhood.pair_relation.capacity,)
        if self.method.artificial_viscosity is None:
            artificial = ArtificialViscosityResult(
                force=jnp.zeros_like(position),
                pair_power=jnp.zeros(pair_shape, dtype=position.dtype),
                dissipation_rate=jnp.zeros((), dtype=position.dtype),
                positive_power_defect=jnp.zeros((), dtype=position.dtype),
                active_pairs=jnp.zeros((), dtype=jnp.int32),
            )
        else:
            artificial = sph_artificial_viscosity_force(
                self.method.artificial_viscosity,
                self.particles,
                density,
                sound_speed,
                velocity,
                neighborhood.pair_relation,
                geometry,
                physical_pairs,
                self.method.kernel,
                self.method.smoothing_length,
                self.execution,
            )
        density_rate = None
        density_diffusion = None
        if isinstance(self.method.density, ContinuityDensityPlan):
            density_rate = sph_continuity_density_rate(
                self.particles.safe_masses,
                velocity,
                neighborhood.pair_relation,
                geometry,
                physical_pairs,
                self.method.kernel,
                self.method.smoothing_length,
                particle_count=self.particles.capacity,
                execution=self.execution,
                precision=self.precision,
            )
            if self.method.density_diffusion is not None:
                density_diffusion = _evaluate_density_diffusion(
                    self.method.density_diffusion,
                    self.particles,
                    density,
                    sound_speed,
                    self.material,
                    neighborhood.pair_relation,
                    geometry,
                    physical_pairs,
                    self.method.kernel,
                    self.method.smoothing_length,
                    self.execution,
                    self.precision,
                    None if surface is None else surface.smooth_weight,
                )
                density_rate = density_rate + density_diffusion.rate
        return _WeaklyCompressibleSPHEvaluation(
            position,
            velocity,
            density,
            pressure,
            neighborhood,
            geometry,
            physical_pairs,
            pressure_gradient,
            -pressure_gradient,
            viscous,
            artificial,
            density_diffusion,
            surface,
            external,
            density_rate,
            wall_result,
            wall_fluid_extra,
        )

    def __call__(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
    ) -> Array:
        evaluation = self._evaluate(time, state, args)
        masses = self.precision.evaluation(self.particles.safe_masses)
        acceleration = (
            evaluation.pressure_force
            + evaluation.viscous.force
            + evaluation.artificial.force
            + evaluation.wall_fluid_force_extra
        ) / masses[:, None] + evaluation.external_acceleration
        acceleration = jnp.where(self.particles.active_mask[:, None], acceleration, 0.0)
        return self.state_layout.pack_rate(
            evaluation.velocity,
            acceleration,
            evaluation.density_rate,
        )

    def wall_interaction(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
    ) -> WallInteractionResult | None:
        """Evaluate the coupled fluid-wall interaction and reaction forces."""
        return self._evaluate(time, state, args).wall_interaction

    def wall_torque(
        self,
        time: ArrayLike,
        state: ArrayLike,
        reference_point: ArrayLike,
        args: object = None,
        /,
    ) -> Array:
        """Compute net hydrodynamic torque on the coupled wall about reference_point."""
        interaction = self.wall_interaction(time, state, args)
        if interaction is None:
            raise ValueError("wall_torque requires a coupled wall boundary.")
        return interaction.torque(reference_point)

    def implicit_viscosity_step(
        self,
        time: ArrayLike,
        state: ArrayLike,
        step_size: ArrayLike,
        args: object = None,
        /,
        *,
        boundary: WeilerSDFBoundaryState | None = None,
    ) -> ImplicitWeilerViscosityResult:
        """Apply one implicit Weiler SPD viscosity solve to the current WCSPH state."""
        del time, args
        if not isinstance(self.method.physical_viscosity, ImplicitWeilerViscosityPlan):
            raise ValueError(
                "implicit_viscosity_step requires ImplicitWeilerViscosityPlan."
            )
        state_ = self.state_layout.validate(state)
        position, velocity, state_density = self.state_layout.unpack(state_)
        neighborhood = self.neighborhood.build(position)
        position = neighborhood.require_success(position)
        geometry = particle_pair_geometry(
            position, neighborhood.pair_relation, box=self.neighborhood.box
        )
        physical_pairs = self._physical_pair_mask(geometry)
        density = (
            self._summation_density(neighborhood, geometry, physical_pairs)
            if state_density is None
            else self.precision.evaluation(state_density)
        )
        safe_density = jnp.where(
            self.particles.active_mask,
            density,
            _material_reference_density(self.material, density.dtype),
        )
        pressure = self.precision.evaluation(self.material.pressure(safe_density))
        return self.method.physical_viscosity.solve(
            self.particles,
            neighborhood.pair_relation,
            geometry,
            velocity,
            safe_density,
            step_size,
            kernel=self.method.kernel,
            smoothing_length=self.method.smoothing_length,
            physical_pairs=physical_pairs,
            pressure=pressure,
            mu_i_parameters=self.method.mu_i_parameters,
            boundary=boundary,
            execution=self.execution,
            precision=self.precision,
        )

    def graph_view(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
        *,
        directed: bool = True,
    ) -> GraphIR:
        evaluation = self._evaluate(time, state, args)
        return particle_graph_view(
            self.particles,
            evaluation.neighborhood,
            evaluation.position,
            directed=directed,
            edge_mask=evaluation.physical_pairs,
            geometry=evaluation.geometry,
        )

    @staticmethod
    def _angular_sum(position: Array, vector: Array, active: Array, /) -> Array:
        dimension = position.shape[-1]
        if dimension == 1:
            return jnp.zeros((), dtype=position.dtype)
        if dimension == 2:
            return compensated_sum(
                position[:, 0] * vector[:, 1] - position[:, 1] * vector[:, 0],
                where=active,
            )
        if dimension == 3:
            return compensated_sum(
                jnp.cross(position, vector), axis=0, where=active[:, None]
            )
        raise ValueError("Angular diagnostics support dimensions 1, 2, and 3.")

    def diagnostics(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
    ) -> WeaklyCompressibleSPHDiagnostics:
        evaluation = self._evaluate(time, state, args)
        active = self.particles.active_mask
        masses = self.precision.certification(self.particles.safe_masses)
        position = self.precision.certification(evaluation.position)
        velocity = self.precision.certification(evaluation.velocity)
        density = self.precision.certification(evaluation.density)
        momentum = masses[:, None] * velocity
        pressure_force = self.precision.certification(evaluation.pressure_force)
        viscous_force = self.precision.certification(evaluation.viscous.force)
        artificial_force = self.precision.certification(evaluation.artificial.force)
        external_force = masses[:, None] * self.precision.certification(
            evaluation.external_acceleration
        )
        kinetic_terms = 0.5 * masses * jnp.sum(velocity * velocity, axis=-1)
        internal_terms = masses * self.material.specific_internal_energy(density)
        # Positions, velocities, and external accelerations are zeroed outside
        # `active`; masking the logical particles keeps these reductions
        # independent of particle capacity.
        pressure_kinetic_power = compensated_sum(
            jnp.sum(velocity * pressure_force, axis=-1), where=active
        )
        if evaluation.density_rate is None:
            internal_energy_rate = compensated_sum(
                jnp.sum(velocity * evaluation.pressure_gradient, axis=-1),
                where=active,
            )
        else:
            internal_energy_rate = compensated_sum(
                masses * evaluation.pressure / density**2 * evaluation.density_rate,
                where=active,
            )
        diffusion_energy_rate = (
            jnp.zeros((), dtype=density.dtype)
            if evaluation.density_diffusion is None
            else compensated_sum(
                masses
                * evaluation.pressure
                / density**2
                * evaluation.density_diffusion.rate,
                where=active,
            )
        )
        pressure_internal_rate = internal_energy_rate - diffusion_energy_rate
        external_power = compensated_sum(
            jnp.sum(velocity * external_force, axis=-1), where=active
        )
        counts = jnp.zeros((self.particles.capacity,), dtype=jnp.int32)
        increments = evaluation.physical_pairs.astype(jnp.int32)
        pairs = evaluation.neighborhood.pair_relation
        counts = counts.at[pairs.left_indices].add(increments)
        counts = counts.at[pairs.right_indices].add(increments)
        density_mean = (
            compensated_sum(density, where=active) / self.particles.active_count
        )
        reference = _material_reference_density(self.material, density.dtype)
        reference_error = jnp.max(jnp.where(active, jnp.abs(density - reference), 0.0))
        pressure_balance = pressure_kinetic_power + pressure_internal_rate
        total_energy_rate = (
            pressure_balance
            - evaluation.viscous.dissipation_rate
            - evaluation.artificial.dissipation_rate
            + diffusion_energy_rate
            + external_power
        )
        net_wall_reaction = None
        wall_torque_val = None
        if evaluation.wall_interaction is not None:
            net_wall_reaction = compensated_sum(
                self.precision.certification(evaluation.wall_interaction.wall_reaction),
                axis=0,
            )
            if self.particles.ambient_dimension in (2, 3):
                ref_point = (
                    jnp.zeros((self.particles.ambient_dimension,), dtype=position.dtype)
                    if self.wall_boundary is None
                    or self.wall_boundary.torque_reference is None
                    else self.wall_boundary.torque_reference.astype(position.dtype)
                )
                wall_torque_val = evaluation.wall_interaction.torque(ref_point)
            else:
                wall_torque_val = jnp.zeros((), dtype=position.dtype)
        return WeaklyCompressibleSPHDiagnostics(
            density_minimum=jnp.min(jnp.where(active, density, jnp.inf)),
            density_maximum=jnp.max(jnp.where(active, density, -jnp.inf)),
            density_mean=density_mean,
            reference_density_error=reference_error,
            neighbor_count_minimum=jnp.min(
                jnp.where(active, counts, jnp.iinfo(jnp.int32).max)
            ),
            neighbor_count_maximum=jnp.max(jnp.where(active, counts, 0)),
            total_mass=compensated_sum(masses, where=active),
            linear_momentum=compensated_sum(momentum, axis=0, where=active[:, None]),
            angular_momentum=self._angular_sum(position, momentum, active),
            kinetic_energy=compensated_sum(kinetic_terms, where=active),
            internal_energy=compensated_sum(internal_terms, where=active),
            total_energy=compensated_sum(kinetic_terms, where=active)
            + compensated_sum(internal_terms, where=active),
            pressure_kinetic_power=pressure_kinetic_power,
            internal_energy_rate=internal_energy_rate,
            pressure_energy_balance_defect=pressure_balance,
            viscous_power=-evaluation.viscous.dissipation_rate,
            viscous_dissipation_rate=evaluation.viscous.dissipation_rate,
            viscous_positive_power_defect=evaluation.viscous.positive_power_defect,
            artificial_viscosity_power=-evaluation.artificial.dissipation_rate,
            artificial_viscosity_dissipation=evaluation.artificial.dissipation_rate,
            artificial_positive_power_defect=evaluation.artificial.positive_power_defect,
            density_diffusion_energy_rate=diffusion_energy_rate,
            density_variance_rate=jnp.zeros((), dtype=density.dtype)
            if evaluation.density_diffusion is None
            else evaluation.density_diffusion.variance_rate,
            free_surface_count=jnp.zeros((), dtype=jnp.int32)
            if evaluation.free_surface is None
            else jnp.sum(evaluation.free_surface.hard_mask.astype(jnp.int32)),
            free_surface_ambiguity_count=jnp.zeros((), dtype=jnp.int32)
            if evaluation.free_surface is None
            else jnp.sum(evaluation.free_surface.ambiguous_mask.astype(jnp.int32)),
            external_force=compensated_sum(external_force, axis=0, where=active[:, None]),
            external_power=external_power,
            total_energy_rate=total_energy_rate,
            net_pressure_force=compensated_sum(pressure_force, axis=0),
            net_viscous_force=compensated_sum(viscous_force, axis=0),
            net_artificial_force=compensated_sum(artificial_force, axis=0),
            net_viscous_torque=self._angular_sum(position, viscous_force, active),
            active_pairs=jnp.sum(evaluation.physical_pairs.astype(jnp.int32)),
            pair_count=evaluation.neighborhood.pair_count,
            maximum_cell_occupancy=evaluation.neighborhood.maximum_cell_occupancy,
            neighborhood_successful=evaluation.neighborhood.successful,
            admissible=jnp.all(
                jnp.where(active, self.material.admissible(density), True)
            ),
            wall_interaction=evaluation.wall_interaction,
            net_wall_reaction_force=net_wall_reaction,
            wall_torque=wall_torque_val,
        )

    def stable_step(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: object = None,
        /,
    ) -> WeaklyCompressibleSPHStepRestriction:
        evaluation = self._evaluate(time, state, args)
        sound_speed = self.material.sound_speed(evaluation.density)
        maximum_sound_speed = jnp.max(
            jnp.where(self.particles.active_mask, sound_speed, 0.0)
        )
        acoustic = (
            self.method.acoustic_cfl
            * self.method.smoothing_length
            / jnp.maximum(maximum_sound_speed, jnp.finfo(sound_speed.dtype).tiny)
        )
        masses = self.precision.evaluation(self.particles.safe_masses)
        acceleration = (
            evaluation.pressure_force
            + evaluation.viscous.force
            + evaluation.artificial.force
            + evaluation.wall_fluid_force_extra
        ) / masses[:, None] + evaluation.external_acceleration
        acc_sq = jnp.sum(acceleration * acceleration, axis=-1)
        zero_acc = jnp.asarray(0.0, dtype=acc_sq.dtype)
        one_acc = jnp.asarray(1.0, dtype=acc_sq.dtype)
        acc_mag = jnp.where(
            acc_sq > zero_acc,
            jnp.sqrt(jnp.where(acc_sq > zero_acc, acc_sq, one_acc)),
            zero_acc,
        )
        maximum_acceleration = jnp.max(
            jnp.where(self.particles.active_mask, acc_mag, zero_acc)
        )
        has_accel = maximum_acceleration > zero_acc
        safe_accel = jnp.where(has_accel, maximum_acceleration, one_acc)
        force = jnp.where(
            has_accel,
            self.method.force_cfl
            * jnp.sqrt(
                jnp.asarray(self.method.smoothing_length, dtype=acc_sq.dtype) / safe_accel
            ),
            jnp.asarray(jnp.inf, dtype=acoustic.dtype),
        )
        minimum_density = jnp.min(
            jnp.where(self.particles.active_mask, evaluation.density, jnp.inf)
        )
        viscous = _viscous_step_limit(
            self.method.physical_viscosity,
            self.method.smoothing_length,
            self.method.viscous_cfl,
            minimum_density,
            acoustic.dtype,
        )
        return WeaklyCompressibleSPHStepRestriction(
            acoustic=acoustic,
            force=force,
            viscous=viscous,
            selected=jnp.minimum(acoustic, jnp.minimum(force, viscous)),
        )

    def linearize(
        self,
        time: Array,
        state: Array,
        args: object = None,
        /,
    ) -> tuple[
        PyTree[Array],
        Callable[[PyTree[Any]], PyTree[Array]],
        Callable[[PyTree[Any]], tuple[PyTree[Array]]],
    ]:
        linearization = la.prepare_linearization(
            lambda current: self(time, current, args), state
        )
        return (
            linearization.primal,
            linearization.pushforward,
            lambda cotangent: (linearization.pullback(cotangent),),
        )


__all__ = [
    "ExternalParticleAcceleration",
    "FourtakasDensityDiffusionPlan",
    "MarroneUmbrellaFreeSurfacePlan",
    "MarroneUmbrellaFreeSurfaceState",
    "PreparedWeaklyCompressibleSPHDynamics",
    "WallBoundaryState",
    "WeaklyCompressibleSPHDiagnostics",
    "WeaklyCompressibleSPHMethodPlan",
    "WeaklyCompressibleSPHStepRestriction",
    "detect_marrone_umbrella_free_surface",
    "fourtakas_hydrostatic_density_diffusion",
    "pade11_density_step",
]
