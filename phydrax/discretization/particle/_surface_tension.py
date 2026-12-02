#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    ConjugateGradient,
    FailurePolicy,
    GMRES,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorCapabilities,
    OperatorProperties,
    solve,
    TolerancePolicy,
)
from ...sparse import EdgeRelation
from ...typing import parse
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import (
    ParticleAccumulation,
    ParticleExecutionPolicy,
    ParticlePrecisionPolicy,
)
from ._smoothing import AbstractSPHSmoothingKernel


ImplicitSurfaceTensionSolver: TypeAlias = Literal["cg", "gmres"]


def _slab_projection_host(
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    s_nodes: np.ndarray,
    gl_t: np.ndarray,
    gl_w: np.ndarray,
    /,
) -> np.ndarray:
    """Evaluate 1D Radon/slab projection S_d(s) = int_{R^{d-1}} W_d(sqrt(s^2 + |tau|^2)) dtau."""
    r_supp = float(kernel.support_factor) * smoothing_length
    dim = kernel.dimension
    slab = np.zeros_like(s_nodes, dtype=np.float64)
    for idx, s_val in enumerate(s_nodes):
        if dim == 1:
            slab[idx] = float(
                np.asarray(
                    kernel.value(jnp.asarray(s_val, dtype=jnp.float64), smoothing_length)
                )
            )
        elif dim == 2:
            half_len = float(np.sqrt(max(r_supp * r_supp - s_val * s_val, 0.0)))
            tau_nodes = half_len * 0.5 * (gl_t + 1.0)
            tau_weights = half_len * 0.5 * gl_w
            r_vals = np.sqrt(s_val * s_val + tau_nodes * tau_nodes)
            w_vals = np.asarray(
                kernel.value(jnp.asarray(r_vals, dtype=jnp.float64), smoothing_length),
                dtype=np.float64,
            )
            slab[idx] = 2.0 * float(np.sum(tau_weights * w_vals))
        else:
            u_nodes = 0.5 * (r_supp - s_val) * gl_t + 0.5 * (r_supp + s_val)
            u_weights = 0.5 * (r_supp - s_val) * gl_w
            w_vals = np.asarray(
                kernel.value(jnp.asarray(u_nodes, dtype=jnp.float64), smoothing_length),
                dtype=np.float64,
            )
            slab[idx] = 2.0 * float(np.pi) * float(np.sum(u_weights * w_vals * u_nodes))
    return slab


def _he2014_calibration_host(
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    quadrature_order: int,
    /,
) -> tuple[float, float]:
    """Compute exact half-interface energy integral and central-force virial factor on host.

    For single-convolved ``grad c_i = sum_j V_j grad_i W_ij``, a flat half-space
    has ``|grad c(s)| = S_d(s)`` for ``s in [0, R]``, giving:

    - ``half_energy = 0.5 * int_0^R S_d(s)^2 ds`` so ``kappa_s = sigma / half_energy``
      reproduces ``E = sigma * Area`` exactly;
    - ``half_virial = 0.5 * int_0^R S_d(s)^2 * Phi_d(s) ds`` with
      ``Phi_d(s) = d * C_d(s) - s * S_d(s)``, so ``force_factor = (d - 1) * half_energy / half_virial``
      reproduces the exact Young-Laplace virial pressure ``sigma * (d - 1) / R``.
    """
    r_supp = float(kernel.support_factor) * smoothing_length
    gl_t, gl_w = np.polynomial.legendre.leggauss(quadrature_order)
    s_nodes = 0.5 * r_supp * (gl_t + 1.0)
    s_weights = 0.5 * r_supp * gl_w
    dim = kernel.dimension
    slab = _slab_projection_host(kernel, smoothing_length, s_nodes, gl_t, gl_w)
    half_energy = 0.5 * float(np.sum(s_weights * slab * slab))
    if dim == 1:
        return half_energy, 1.0
    cumulative = np.zeros_like(s_nodes, dtype=np.float64)
    for idx, s_val in enumerate(s_nodes):
        u_nodes = 0.5 * s_val * (gl_t + 1.0)
        u_weights = 0.5 * s_val * gl_w
        u_slab = _slab_projection_host(kernel, smoothing_length, u_nodes, gl_t, gl_w)
        cumulative[idx] = 0.5 + float(np.sum(u_weights * u_slab))
    phi = float(dim) * cumulative - s_nodes * slab
    half_virial = 0.5 * float(np.sum(s_weights * slab * slab * phi))
    force_factor = float(dim - 1) * half_energy / half_virial
    return half_energy, force_factor


def _surface_laplacian_constants_host(
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    regularization: float,
    quadrature_order: int = 32,
    /,
) -> tuple[float, float]:
    """Compute (d-1)-dimensional surface kernel and Laplace-Beltrami normalizations on host."""
    dim = kernel.dimension
    if dim == 1:
        return 1.0, 1.0
    r_supp = float(kernel.support_factor) * smoothing_length
    gl_t, gl_w = np.polynomial.legendre.leggauss(quadrature_order)
    s_nodes = 0.5 * r_supp * (gl_t + 1.0)
    s_weights = 0.5 * r_supp * gl_w
    w_vals = np.asarray(
        kernel.value(jnp.asarray(s_nodes, dtype=jnp.float64), smoothing_length),
        dtype=np.float64,
    )
    dw_dr = np.asarray(
        kernel.radial_derivative(
            jnp.asarray(s_nodes, dtype=jnp.float64), smoothing_length
        ),
        dtype=np.float64,
    )
    psi = np.maximum(
        -2.0
        * s_nodes
        * dw_dr
        / (s_nodes * s_nodes + regularization * smoothing_length**2),
        0.0,
    )
    if dim == 2:
        w_integral = 2.0 * float(np.sum(s_weights * w_vals))
        psi_integral = 2.0 * float(np.sum(s_weights * psi * (s_nodes * s_nodes)))
        target = 2.0
    else:
        w_integral = 2.0 * float(np.pi) * float(np.sum(s_weights * w_vals * s_nodes))
        psi_integral = 2.0 * float(np.pi) * float(np.sum(s_weights * psi * (s_nodes**3)))
        target = 4.0
    return 1.0 / w_integral, target / psi_integral


def _dense_unordered_pair_relation(particle_count: int, /) -> ParticlePairRelation:
    """Build a canonical unordered all-pairs relation for ``particle_count`` particles."""
    if particle_count <= 1:
        empty = jnp.zeros((0,), dtype=jnp.int32)
        empty_id = jnp.zeros((0,), dtype=jnp.int64)
        empty_valid = jnp.zeros((0,), dtype=jnp.bool_)
        edge = EdgeRelation(
            empty,
            empty,
            source_size=particle_count,
            target_size=particle_count,
            valid=empty_valid,
        )
        schema_id = canonical_fingerprint(
            {"kind": "dense-surface-tension-pairs", "count": particle_count}
        )
        return ParticlePairRelation(
            edge,
            empty_id,
            empty_id,
            source_support_id="surface-tension-particles",
            target_support_id="surface-tension-particles",
            same_set=True,
            unordered=True,
            relation_schema_id=schema_id,
        )
    left, right = jnp.triu_indices(particle_count, k=1)
    left_i32 = left.astype(jnp.int32)
    right_i32 = right.astype(jnp.int32)
    valid = jnp.ones(left_i32.shape, dtype=jnp.bool_)
    edge = EdgeRelation(
        left_i32,
        right_i32,
        source_size=particle_count,
        target_size=particle_count,
        valid=valid,
    )
    schema_id = canonical_fingerprint(
        {"kind": "dense-surface-tension-pairs", "count": particle_count}
    )
    return ParticlePairRelation(
        edge,
        left_i32.astype(jnp.int64),
        right_i32.astype(jnp.int64),
        source_support_id="surface-tension-particles",
        target_support_id="surface-tension-particles",
        same_set=True,
        unordered=True,
        relation_schema_id=schema_id,
    )


def _resolve_pair_inputs(
    positions: Array,
    pairs: ParticlePairRelation | None,
    geometry: ParticlePairGeometry | None,
    box: ParticleBox | None,
) -> tuple[ParticlePairRelation, ParticlePairGeometry]:
    count = positions.shape[0]
    pairs_ = _dense_unordered_pair_relation(count) if pairs is None else pairs
    if not isinstance(pairs_, ParticlePairRelation):
        raise TypeError("pairs must be a ParticlePairRelation or None.")
    if pairs_.relation.source_size != count or pairs_.relation.target_size != count:
        raise ValueError("pairs size must match particle count.")
    if geometry is None:
        geometry_ = particle_pair_geometry(positions, pairs_, box=box)
    else:
        if not isinstance(geometry, ParticlePairGeometry):
            raise TypeError("geometry must be a ParticlePairGeometry or None.")
        geometry_ = geometry
    return pairs_, geometry_


def _validate_particle_fields(
    positions: ArrayLike,
    masses: ArrayLike,
    density: ArrayLike,
    dimension: int,
    active_mask: ArrayLike | None,
    precision: ParticlePrecisionPolicy,
) -> tuple[Array, Array, Array, Array]:
    pos = precision.geometry(positions)
    if pos.ndim != 2 or pos.shape[1] != dimension:
        raise ValueError("positions must have shape (particles, kernel.dimension).")
    count = pos.shape[0]
    m = precision.evaluation(masses)
    rho = precision.evaluation(density)
    if m.shape != (count,) or rho.shape != (count,):
        raise ValueError("masses and density must have shape (particles,).")
    if active_mask is None:
        active = jnp.ones((count,), dtype=jnp.bool_)
    else:
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        if active.shape != (count,):
            raise ValueError("active_mask must have shape (particles,).")
    return pos, m, rho, active


@final
class He2014SurfaceTensionResult(StrictModule):
    """Conservative diffuse-interface surface-tension force and energy diagnostics."""

    force: Array
    pair_force: Array
    color_field: Array
    color_gradient: Array
    surface_energy_density: Array
    total_surface_energy: Array
    net_force: Array
    virial_laplace_pressure: Array
    successful: Array


@final
class He2014SurfaceTensionPlan(StrictModule, NonTrainableState):
    """Diffuse-interface free-energy surface tension (He et al. 2014).

    Computes the self-inclusive smoothed color field ``c_i = sum_j V_j W_ij``,
    single-convolved exact color gradient ``grad c_i = sum_j V_j grad_i W_ij``,
    squared surface energy density ``e_i = 0.5 * ||grad c_i||^2``, and strictly
    pairwise-antisymmetric central capillary force

    ``F_ij = gamma_f * kappa_s * V_i * V_j * (e_i + e_j) * grad_i W_ij``,

    calibrated so both total surface energy ``sigma * Area`` and Young-Laplace
    virial pressure ``sigma * (d - 1) / R`` are matched while conserving linear
    and angular momentum to machine precision.
    """

    kernel: AbstractSPHSmoothingKernel
    smoothing_length: float = eqx.field(static=True)
    surface_tension: float = eqx.field(static=True)
    energy_calibration: float = eqx.field(static=True)
    force_calibration: float = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        surface_tension: float,
        /,
        *,
        energy_calibration: float | None = None,
        quadrature_order: int = 24,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        if kernel.dimension not in (1, 2, 3):
            raise ValueError("He2014SurfaceTensionPlan supports dimensions 1, 2, and 3.")
        h = float(smoothing_length)
        sigma = float(surface_tension)
        order = int(quadrature_order)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("surface_tension must be finite and non-negative.")
        if order < 4:
            raise ValueError("quadrature_order must be at least 4.")
        half_energy, force_factor = _he2014_calibration_host(kernel, h, order)
        if energy_calibration is None:
            kappa_s = 0.0 if sigma == 0.0 else sigma / half_energy
        else:
            kappa_s = float(energy_calibration)
            if not np.isfinite(kappa_s) or kappa_s < 0.0:
                raise ValueError("energy_calibration must be finite and non-negative.")
        self.kernel = kernel
        self.smoothing_length = h
        self.surface_tension = sigma
        self.energy_calibration = kappa_s
        self.force_calibration = force_factor
        self.quadrature_order = order
        self.plan_id = canonical_fingerprint(
            {
                "kind": "he2014-surface-tension-plan",
                "kernel": kernel.kernel_id,
                "smoothing_length": h,
                "surface_tension": sigma,
                "energy_calibration": kappa_s,
                "force_calibration": force_factor,
                "quadrature_order": order,
            }
        )

    def evaluate(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        density: ArrayLike,
        /,
        *,
        pairs: ParticlePairRelation | None = None,
        geometry: ParticlePairGeometry | None = None,
        active_mask: ArrayLike | None = None,
        box: ParticleBox | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> He2014SurfaceTensionResult:
        """Evaluate smoothed color field, surface energy, and conservative force."""
        exec_policy = ParticleExecutionPolicy() if execution is None else execution
        prec_policy = ParticlePrecisionPolicy() if precision is None else precision
        pos, masses_, rho, active = _validate_particle_fields(
            positions, masses, density, self.kernel.dimension, active_mask, prec_policy
        )
        count = pos.shape[0]
        pairs_, geom = _resolve_pair_inputs(pos, pairs, geometry, box)
        dtype = rho.dtype
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        support = self.kernel.support_radius(h)

        left = pairs_.left_indices
        right = pairs_.right_indices
        valid = (
            geom.valid
            & active[left]
            & active[right]
            & (geom.distance > 0.0)
            & (geom.distance < support)
        )
        safe_rho = jnp.where(active & (rho > 0.0), rho, 1.0)
        volumes = jnp.where(active & (rho > 0.0), masses_ / safe_rho, 0.0)

        w_pair = jnp.where(valid, self.kernel.value(geom.distance, h), 0.0)
        grad_w = jnp.where(
            valid[:, None],
            self.kernel.gradient(geom.displacement, geom.distance, h),
            0.0,
        )

        # Self-inclusive smoothed color field c_i = sum_j V_j W_ij.
        color_neighbors = scatter_pair_sum(
            pairs_,
            volumes[right] * w_pair,
            volumes[left] * w_pair,
            size=count,
            accumulation=exec_policy.accumulation,
            valid=valid,
        )
        w_self = self.kernel.value(jnp.zeros((), dtype=dtype), h)
        color = jnp.where(active, volumes * w_self + color_neighbors, 0.0)

        # Single-convolved exact color gradient grad c_i = sum_j V_j grad_i W_ij.
        # For right particle r, grad_r W_rl = -grad_l W_lr.
        grad_c = scatter_pair_sum(
            pairs_,
            volumes[right, None] * grad_w,
            -volumes[left, None] * grad_w,
            size=count,
            accumulation=exec_policy.accumulation,
            valid=valid,
        )
        grad_c = jnp.where(active[:, None], grad_c, 0.0)
        energy_density = jnp.asarray(0.5, dtype=dtype) * jnp.sum(grad_c * grad_c, axis=-1)
        kappa_s = jnp.asarray(self.energy_calibration, dtype=dtype)
        total_energy = kappa_s * jnp.sum(volumes * energy_density)

        # Calibrated pairwise-antisymmetric central capillary force.
        pair_coeff = (
            jnp.asarray(self.force_calibration, dtype=dtype)
            * kappa_s
            * volumes[left]
            * volumes[right]
            * (energy_density[left] + energy_density[right])
        )
        pair_force = jnp.where(valid[:, None], pair_coeff[:, None] * grad_w, 0.0)
        force = scatter_pair_exchange(
            pairs_,
            prec_policy.accumulation(pair_force),
            size=count,
            accumulation=exec_policy.accumulation,
            valid=valid,
        )
        force_out = prec_policy.output(jnp.where(active[:, None], force, 0.0))
        net_force = jnp.sum(force_out, axis=0)

        total_volume = jnp.sum(volumes)
        safe_volume = jnp.where(total_volume > 0.0, total_volume, 1.0)
        virial = -jnp.sum(pos.astype(dtype) * force_out.astype(dtype))
        virial_laplace = jnp.where(
            total_volume > 0.0,
            virial / (jnp.asarray(self.kernel.dimension, dtype=dtype) * safe_volume),
            0.0,
        )
        successful = (
            jnp.all(jnp.isfinite(force_out))
            & jnp.all(jnp.isfinite(color))
            & jnp.isfinite(total_energy)
        )
        return He2014SurfaceTensionResult(
            force=force_out,
            pair_force=prec_policy.output(pair_force),
            color_field=prec_policy.output(color),
            color_gradient=prec_policy.output(grad_c),
            surface_energy_density=prec_policy.output(energy_density),
            total_surface_energy=prec_policy.output(total_energy),
            net_force=prec_policy.output(net_force),
            virial_laplace_pressure=prec_policy.output(virial_laplace),
            successful=successful,
        )


def _laplacian_action(
    vector: Array,
    pairs: ParticlePairRelation,
    pair_weights: Array,
    valid: Array,
    *,
    particle_count: int,
    accumulation: ParticleAccumulation,
) -> Array:
    """Evaluate symmetric positive-semidefinite graph Laplacian (L u)_i = sum_j w_ij (u_i - u_j)."""
    left = pairs.left_indices
    right = pairs.right_indices
    diff = vector[left] - vector[right]
    pair_flux = jnp.where(valid[:, None], pair_weights[:, None] * diff, 0.0)
    return scatter_pair_exchange(
        pairs,
        pair_flux,
        size=particle_count,
        accumulation=accumulation,
        valid=valid,
    )


@final
class ImplicitSurfaceTensionOperator(AbstractLinearOperator):
    """Matrix-free SPD operator ``A = M + dt^2 * sigma * L_surf`` (Jeske et al. 2023).

    Acts on velocity arrays of shape ``(particles, dimension)`` in the Euclidean
    inner product. Because ``M = diag(m_i) > 0`` on active particles and
    ``L_surf`` has symmetric non-negative edge weights ``w_ij >= 0``, ``A`` is
    strictly symmetric positive definite for arbitrary particle masses and
    arbitrary timestep ``dt > 0``.
    """

    masses: Array
    pairs: ParticlePairRelation
    pair_weights: Array
    valid: Array
    active_mask: Array
    diagonal: Array
    step_size: Array
    surface_tension: Array
    particle_count: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    accumulation: ParticleAccumulation = eqx.field(static=True)

    def __init__(
        self,
        masses: Array,
        pairs: ParticlePairRelation,
        pair_weights: Array,
        valid: Array,
        active_mask: Array,
        step_size: Array,
        surface_tension: Array,
        *,
        dimension: int,
        accumulation: ParticleAccumulation = "deterministic",
        operator_id: str | None = None,
    ) -> None:
        count = masses.shape[0]
        dtype = masses.dtype
        space = ArraySpace((count, dimension), dtype=dtype)
        coeff = step_size * step_size * surface_tension
        weight_sum = scatter_pair_sum(
            pairs,
            pair_weights,
            pair_weights,
            size=count,
            accumulation=accumulation,
            valid=valid,
        )
        diag_scalar = jnp.where(
            active_mask,
            masses + coeff * weight_sum,
            jnp.ones((), dtype=dtype),
        )
        diagonal = jnp.broadcast_to(diag_scalar[:, None], (count, dimension))

        self.source = space
        self.target = space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={"positive_definite": "construction"},
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.masses = masses
        self.pairs = pairs
        self.pair_weights = pair_weights
        self.valid = valid
        self.active_mask = active_mask
        self.diagonal = diagonal
        self.step_size = step_size
        self.surface_tension = surface_tension
        self.particle_count = count
        self.dimension = dimension
        self.accumulation = accumulation
        self.operator_id = (
            canonical_fingerprint(
                {
                    "kind": "jeske2023-implicit-surface-tension-operator",
                    "source": space.space_id,
                    "pairs": pairs.relation_schema_id,
                    "accumulation": accumulation,
                }
            )
            if operator_id is None
            else str(operator_id)
        )

    def _apply(self, vector: Array) -> Array:
        masked = jnp.where(self.active_mask[:, None], vector, 0.0)
        lap = _laplacian_action(
            masked,
            self.pairs,
            self.pair_weights,
            self.valid,
            particle_count=self.particle_count,
            accumulation=self.accumulation,
        )
        coeff = self.step_size * self.step_size * self.surface_tension
        active_out = self.masses[:, None] * masked + coeff * lap
        return jnp.where(self.active_mask[:, None], active_out, vector)

    def mv(self, vector: PyTree[Any], /) -> Array:
        validated = jnp.asarray(self.source.validate(vector))
        return self._apply(validated)

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        validated = jnp.asarray(self.target.validate(vector))
        return self._apply(validated)

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        return self.transpose_mv(vector)

    def _assemble_diagonal(self, /) -> Array:
        return self.diagonal.reshape((-1,))

    def _materialize(self, /) -> Array:
        size = self.particle_count * self.dimension
        basis = jnp.eye(size, dtype=self.masses.dtype).reshape(
            (size, self.particle_count, self.dimension)
        )
        columns = jax.vmap(self._apply)(basis).reshape((size, size))
        return columns.T


@final
class Jeske2023SurfaceTensionResult(StrictModule):
    """Implicit SPD surface-tension step output and Krylov solver evidence."""

    velocity: Array
    position: Array
    force: Array
    explicit_force: Array
    net_force: Array
    surface_energy: Array
    capillary_timestep: Array
    solve_result: LinearSolveResult
    successful: Array


@final
class Jeske2023ImplicitSurfaceTensionPlan(StrictModule, NonTrainableState):
    """Implicit SPD surface-tension solver (Jeske et al. 2023).

    Formulates the unconditionally stable backward-Euler surface-tension step:

    ``(M + dt^2 * sigma * L_surf) v^{n+1} = M v^* + dt * F_explicit(x^n)``,
    ``x^{n+1} = x^n + dt * v^{n+1}``,

    where ``F_explicit = -sigma * L_surf x^n`` and ``L_surf`` is the symmetric
    positive-semidefinite Brookshaw/SPH surface Laplacian. When particle masses
    are uniform this is algebraically identical to
    ``(I + dt^2 * (sigma / rho) * L_hat) v^{n+1} = v^* + dt * f_explicit``, while
    retaining exact Euclidean symmetry and strict positive definiteness even for
    variable-mass adaptive particle distributions. Solved matrix-free through
    ``phydrax.linalg.solve`` with ``ConjugateGradient`` or ``GMRES``.
    """

    kernel: AbstractSPHSmoothingKernel
    smoothing_length: float = eqx.field(static=True)
    surface_tension: float = eqx.field(static=True)
    solver: ImplicitSurfaceTensionSolver = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    gmres_restart: int = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    weight_scale: float = eqx.field(static=True)
    surface_kernel_scale: float = eqx.field(static=True)
    surface_laplacian_scale: float = eqx.field(static=True)
    surface_completeness_threshold: float = eqx.field(static=True)
    surface_cone_cosine: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        surface_tension: float,
        /,
        *,
        solver: ImplicitSurfaceTensionSolver = "cg",
        relative_tolerance: float = 1e-10,
        absolute_tolerance: float = 1e-12,
        maximum_iterations: int = 500,
        gmres_restart: int = 30,
        regularization: float = 0.01,
        weight_scale: float = 1.0,
        surface_completeness_threshold: float = 0.88,
        surface_cone_cosine: float = 0.55,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        if kernel.dimension not in (1, 2, 3):
            raise ValueError(
                "Jeske2023ImplicitSurfaceTensionPlan supports dimensions 1, 2, and 3."
            )
        solver = parse(solver, ImplicitSurfaceTensionSolver, "solver")
        h = float(smoothing_length)
        sigma = float(surface_tension)
        rtol = float(relative_tolerance)
        atol = float(absolute_tolerance)
        max_iter = int(maximum_iterations)
        restart = int(gmres_restart)
        reg = float(regularization)
        scale = float(weight_scale)
        comp_thr = float(surface_completeness_threshold)
        cone_cos = float(surface_cone_cosine)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("surface_tension must be finite and non-negative.")
        if not np.isfinite(rtol) or not np.isfinite(atol) or rtol < 0.0 or atol < 0.0:
            raise ValueError("Tolerances must be finite and non-negative.")
        if max_iter < 1 or restart < 1:
            raise ValueError("maximum_iterations and gmres_restart must be positive.")
        if not np.isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("weight_scale must be finite and positive.")
        if not np.isfinite(comp_thr) or not (0.0 < comp_thr <= 1.2):
            raise ValueError(
                "surface_completeness_threshold must be finite and in (0, 1.2]."
            )
        if not np.isfinite(cone_cos) or not (-1.0 < cone_cos <= 1.0):
            raise ValueError("surface_cone_cosine must be finite and in (-1, 1].")
        surf_kernel_scale, surf_lap_scale = _surface_laplacian_constants_host(
            kernel, h, reg
        )
        self.kernel = kernel
        self.smoothing_length = h
        self.surface_tension = sigma
        self.solver = solver
        self.relative_tolerance = rtol
        self.absolute_tolerance = atol
        self.maximum_iterations = max_iter
        self.gmres_restart = restart
        self.regularization = reg
        self.weight_scale = scale
        self.surface_kernel_scale = surf_kernel_scale
        self.surface_laplacian_scale = surf_lap_scale
        self.surface_completeness_threshold = comp_thr
        self.surface_cone_cosine = cone_cos
        self.plan_id = canonical_fingerprint(
            {
                "kind": "jeske2023-implicit-surface-tension-plan",
                "kernel": kernel.kernel_id,
                "smoothing_length": h,
                "surface_tension": sigma,
                "solver": solver,
                "relative_tolerance": rtol,
                "absolute_tolerance": atol,
                "maximum_iterations": max_iter,
                "gmres_restart": restart,
                "regularization": reg,
                "weight_scale": scale,
                "surface_completeness_threshold": comp_thr,
                "surface_cone_cosine": cone_cos,
            }
        )

    def _detect_surface_monolayer(
        self,
        pairs: ParticlePairRelation,
        geom: ParticlePairGeometry,
        valid: Array,
        active: Array,
        volumes: Array,
        w_pair: Array,
        grad_w: Array,
        h: Array,
        count: int,
        accumulation: ParticleAccumulation,
        /,
    ) -> Array:
        """Identify the free-surface particle monolayer for tangential Laplace-Beltrami L_surf."""
        dtype = volumes.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        left = pairs.left_indices
        right = pairs.right_indices
        w_self = self.kernel.value(zero, h).astype(dtype)
        completeness = volumes * w_self + scatter_pair_sum(
            pairs,
            volumes[right] * w_pair,
            volumes[left] * w_pair,
            size=count,
            accumulation=accumulation,
            valid=valid,
        )
        # Outward normal = -sum_j V_j grad_i W_ij.
        raw_outward = scatter_pair_sum(
            pairs,
            -volumes[right, None] * grad_w,
            volumes[left, None] * grad_w,
            size=count,
            accumulation=accumulation,
            valid=valid,
        )
        mag_sq = jnp.sum(raw_outward * raw_outward, axis=-1)
        has_norm = mag_sq > jnp.asarray(1e-24, dtype=dtype)
        mag = jnp.where(has_norm, jnp.sqrt(jnp.where(has_norm, mag_sq, one)), one)
        unit_outward = jnp.where(has_norm[:, None], raw_outward / mag[:, None], zero)

        safe_dist = jnp.where(valid, geom.distance, one)
        nbr_dir_left = -geom.displacement / safe_dist[:, None]
        proj_left = jnp.sum(nbr_dir_left * unit_outward[left], axis=-1)
        proj_right = jnp.sum((-nbr_dir_left) * unit_outward[right], axis=-1)
        cone_valid = valid & (geom.distance < jnp.asarray(1.5, dtype=dtype) * h)
        max_proj = (
            jnp.full((count,), -one, dtype=dtype)
            .at[left]
            .max(jnp.where(cone_valid, proj_left, -one))
            .at[right]
            .max(jnp.where(cone_valid, proj_right, -one))
        )
        return (
            active
            & (
                completeness
                < jnp.asarray(self.surface_completeness_threshold, dtype=dtype)
            )
            & (max_proj < jnp.asarray(self.surface_cone_cosine, dtype=dtype))
        )

    def capillary_timestep(self, reference_density: ArrayLike, /) -> Array:
        """Compute the explicit capillary CFL limit ``sqrt(rho * h^3 / (2 * pi * sigma))``."""
        rho = jnp.asarray(reference_density)
        if not jnp.issubdtype(rho.dtype, jnp.inexact):
            rho = rho.astype(jnp.float64)
        dtype = rho.dtype
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        sigma = jnp.asarray(self.surface_tension, dtype=dtype)
        safe_sigma = jnp.where(sigma > 0.0, sigma, 1.0)
        dt_cap = jnp.sqrt(
            rho * (h**3) / (jnp.asarray(2.0 * np.pi, dtype=dtype) * safe_sigma)
        )
        return jnp.where(sigma > 0.0, dt_cap, jnp.asarray(jnp.inf, dtype=dtype))

    def build_operator(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        density: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        pairs: ParticlePairRelation | None = None,
        geometry: ParticlePairGeometry | None = None,
        active_mask: ArrayLike | None = None,
        surface_mask: ArrayLike | None = None,
        box: ParticleBox | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> tuple[ImplicitSurfaceTensionOperator, Array, Array]:
        """Construct the surface-restricted matrix-free SPD operator, explicit force, and energy."""
        exec_policy = ParticleExecutionPolicy() if execution is None else execution
        prec_policy = ParticlePrecisionPolicy() if precision is None else precision
        pos, masses_, rho, active = _validate_particle_fields(
            positions, masses, density, self.kernel.dimension, active_mask, prec_policy
        )
        count, dimension = pos.shape
        pairs_, geom = _resolve_pair_inputs(pos, pairs, geometry, box)
        dtype = rho.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            jnp.any(~jnp.isfinite(dt) | (dt <= zero)),
            "step_size must be finite and positive.",
        )
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        sigma = jnp.asarray(self.surface_tension, dtype=dtype)
        reg = jnp.asarray(self.regularization, dtype=dtype)
        scale = jnp.asarray(self.weight_scale, dtype=dtype)
        support = self.kernel.support_radius(h)

        left = pairs_.left_indices
        right = pairs_.right_indices
        valid = (
            geom.valid
            & active[left]
            & active[right]
            & (geom.distance > zero)
            & (geom.distance < support)
        )
        safe_rho = jnp.where(active & (rho > zero), rho, one)
        volumes = jnp.where(active & (rho > zero), masses_ / safe_rho, zero)
        w_pair = jnp.where(valid, self.kernel.value(geom.distance, h).astype(dtype), zero)
        grad_w = jnp.where(
            valid[:, None],
            self.kernel.gradient(geom.displacement, geom.distance, h).astype(dtype),
            zero,
        )
        if surface_mask is None:
            surface = self._detect_surface_monolayer(
                pairs_,
                geom,
                valid,
                active,
                volumes,
                w_pair,
                grad_w,
                h,
                count,
                exec_policy.accumulation,
            )
        else:
            surface = jnp.asarray(surface_mask, dtype=jnp.bool_)
            if surface.shape != (count,):
                raise ValueError("surface_mask must have shape (particles,).")
            surface = surface & active

        surf_pair = valid & surface[left] & surface[right]
        if dimension == 1:
            area = jnp.where(surface, one, zero)
        else:
            w_scale = jnp.asarray(self.surface_kernel_scale, dtype=dtype)
            w_surf_0 = self.kernel.value(zero, h).astype(dtype) * w_scale
            w_surf_pair = jnp.where(surf_pair, w_pair * w_scale, zero)
            surf_density = w_surf_0 + scatter_pair_sum(
                pairs_,
                w_surf_pair,
                w_surf_pair,
                size=count,
                accumulation=exec_policy.accumulation,
                valid=surf_pair,
            )
            safe_surf_dens = jnp.where(surface & (surf_density > zero), surf_density, one)
            area = jnp.where(surface & (surf_density > zero), one / safe_surf_dens, zero)

        radial_dot = jnp.sum(geom.displacement * grad_w, axis=-1)
        # Surface-restricted Laplace-Beltrami kernel weight (Jeske et al. 2023 §3.2):
        # vanishes identically on flat surfaces and matches sigma * (d - 1) / R on spheres.
        psi = jnp.maximum(
            jnp.asarray(-2.0, dtype=dtype)
            * radial_dot
            / (geom.distance**2 + reg * h * h),
            zero,
        )
        lap_scale = jnp.asarray(self.surface_laplacian_scale, dtype=dtype)
        pair_weights = jnp.where(
            surf_pair,
            scale * lap_scale * area[left] * area[right] * psi,
            zero,
        )
        explicit_pair = jnp.where(
            surf_pair[:, None],
            -sigma * pair_weights[:, None] * geom.displacement,
            zero,
        )
        explicit_force = scatter_pair_exchange(
            pairs_,
            prec_policy.accumulation(explicit_pair),
            size=count,
            accumulation=exec_policy.accumulation,
            valid=surf_pair,
        )
        explicit_force = jnp.where(active[:, None], explicit_force.astype(dtype), zero)
        surface_energy = (
            jnp.asarray(0.5, dtype=dtype)
            * sigma
            * jnp.sum(jnp.where(surf_pair, pair_weights * (geom.distance**2), zero))
        )
        operator = ImplicitSurfaceTensionOperator(
            masses_,
            pairs_,
            pair_weights,
            surf_pair,
            active,
            dt,
            sigma,
            dimension=dimension,
            accumulation=exec_policy.accumulation,
        )
        return operator, explicit_force, surface_energy

    def _default_policy(self, system_size: int) -> LinearSolvePolicy:
        tolerance = TolerancePolicy(
            relative=self.relative_tolerance,
            absolute=self.absolute_tolerance,
            max_steps=self.maximum_iterations,
        )
        failure = FailurePolicy("status")
        match self.solver:
            case "cg":
                return LinearSolvePolicy(
                    ConjugateGradient(),
                    tolerance=tolerance,
                    failure=failure,
                )
            case "gmres":
                restart = min(max(system_size, 1), self.gmres_restart)
                return LinearSolvePolicy(
                    GMRES(restart=restart),
                    tolerance=tolerance,
                    failure=failure,
                )
            case _:
                assert_never(self.solver)

    def step(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        masses: ArrayLike,
        density: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        pairs: ParticlePairRelation | None = None,
        geometry: ParticlePairGeometry | None = None,
        active_mask: ArrayLike | None = None,
        surface_mask: ArrayLike | None = None,
        box: ParticleBox | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
        policy: LinearSolvePolicy | None = None,
        initial_guess: ArrayLike | None = None,
    ) -> Jeske2023SurfaceTensionResult:
        """Advance particle velocities and positions implicitly under surface tension."""
        exec_policy = ParticleExecutionPolicy() if execution is None else execution
        prec_policy = ParticlePrecisionPolicy() if precision is None else precision
        pos, masses_, rho, active = _validate_particle_fields(
            positions, masses, density, self.kernel.dimension, active_mask, prec_policy
        )
        dtype = rho.dtype
        vel = jnp.asarray(velocities, dtype=dtype)
        if vel.shape != pos.shape:
            raise ValueError("velocities must match positions shape.")
        dt = jnp.asarray(step_size, dtype=dtype)
        operator, explicit_force, surface_energy = self.build_operator(
            pos,
            masses_,
            rho,
            dt,
            pairs=pairs,
            geometry=geometry,
            active_mask=active,
            surface_mask=surface_mask,
            box=box,
            execution=exec_policy,
            precision=prec_policy,
        )
        vel_masked = jnp.where(active[:, None], vel, 0.0)
        rhs = jnp.where(
            active[:, None],
            masses_[:, None] * vel_masked + dt * explicit_force,
            0.0,
        )
        solve_policy = (
            self._default_policy(operator.source.size) if policy is None else policy
        )
        guess = (
            vel_masked
            if initial_guess is None
            else jnp.where(active[:, None], jnp.asarray(initial_guess, dtype=dtype), 0.0)
        )
        solve_result = solve(
            LinearSystem(operator),
            rhs,
            policy=solve_policy,
            initial_guess=guess,
        )
        v_solved = jnp.asarray(solve_result.value, dtype=dtype)
        # Constant velocity translations lie in ker(L_surf), so removing the O(rtol)
        # Krylov mean-momentum drift enforces exact momentum conservation without
        # altering the surface-tension operator action L_surf v^{n+1}.
        active_masses = jnp.where(active, masses_, 0.0)
        total_mass = jnp.sum(active_masses)
        safe_total_mass = jnp.where(total_mass > 0.0, total_mass, 1.0)
        momentum_drift = jnp.sum(active_masses[:, None] * (v_solved - vel_masked), axis=0)
        velocity_correction = jnp.where(
            total_mass > 0.0, momentum_drift / safe_total_mass, 0.0
        )
        v_projected = v_solved - velocity_correction[None, :]
        v_next = jnp.where(active[:, None], v_projected, vel)
        x_next = jnp.where(
            active[:, None], pos.astype(dtype) + dt * v_next, pos.astype(dtype)
        )
        implicit_force = jnp.where(
            active[:, None],
            masses_[:, None] * (v_next - vel) / dt,
            0.0,
        )
        net_force = jnp.sum(implicit_force, axis=0)
        active_count = jnp.maximum(jnp.sum(active, dtype=jnp.int32), 1)
        mean_rho = jnp.sum(jnp.where(active, rho, 0.0)) / active_count.astype(dtype)
        dt_cap = self.capillary_timestep(mean_rho)
        successful = (
            solve_result.successful
            & jnp.all(jnp.isfinite(v_next))
            & jnp.all(jnp.isfinite(x_next))
            & jnp.all(jnp.isfinite(implicit_force))
        )
        return Jeske2023SurfaceTensionResult(
            velocity=prec_policy.output(v_next),
            position=prec_policy.output(x_next),
            force=prec_policy.output(implicit_force),
            explicit_force=prec_policy.output(explicit_force),
            net_force=prec_policy.output(net_force),
            surface_energy=prec_policy.output(surface_energy),
            capillary_timestep=prec_policy.output(dt_cap),
            solve_result=solve_result,
            successful=successful,
        )


__all__ = [
    "He2014SurfaceTensionPlan",
    "He2014SurfaceTensionResult",
    "ImplicitSurfaceTensionOperator",
    "ImplicitSurfaceTensionSolver",
    "Jeske2023ImplicitSurfaceTensionPlan",
    "Jeske2023SurfaceTensionResult",
]
