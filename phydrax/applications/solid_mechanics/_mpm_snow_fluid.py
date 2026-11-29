#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Snow, foam, fixed-corotated hyperelastic, and fluid MPM constitutive plans.

Implements:
  - ``NonAssociativeCamClayMPMConstitutivePlan``: finite-strain Hencky NACC with
    tensile cap ``beta * p_0``, exact zero-iteration closed-form elliptic return
    projection, non-associative volumetric/deviatoric hardening, and explicit
    ``p_0 < 0.5 * kappa`` admissibility guard.
  - ``FixedCorotatedMPMConstitutivePlan``: branchless 3x3 polar/signed-SVD
    fixed-corotated hyperelasticity smooth through large rotations and inversion.
  - ``TaitFluidMPMConstitutivePlan``: weakly compressible Tait EOS + viscous
    deviatoric stress.
  - ``GeneralizedNewtonianMPMConstitutivePlan``: Bingham, Herschel-Bulkley,
    Power-Law, and Carreau-Yasuda MPM fluid delegating directly to
    ``phydrax.rheology.GeneralizedNewtonianLaw``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...linalg import (
    determinant_small_linear,
    hermitian_log,
    polar_rotation3,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...rheology import GeneralizedNewtonianLaw
from ...typing import checked
from ._principal_hencky import (
    elastic_principal_metric,
    evaluate_principal_point,
    initialize_metric_state,
    initialize_state_from_stress,
    PrestressedMaterialState,
    principal_trial,
)


_SOLVE3 = SmallLinearSolvePlan(3)


def _scalar_real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.shape != ():
        raise ValueError(f"{name} must be a finite scalar.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    if isinstance(array, Tracer):
        return eqx.error_if(
            array, ~jnp.isfinite(array), f"{name} must be a finite scalar."
        )
    if not bool(jnp.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar.")
    return array


def _validate_admissible[T](values: T, invalid: Array, message: str, /) -> T:
    if isinstance(invalid, Tracer):
        return eqx.error_if(values, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return values


def _embed_3d(deformation: Array, dimension: int) -> Array:
    if dimension == 3:
        return deformation
    embedded = jnp.eye(3, dtype=deformation.dtype)
    return embedded.at[:2, :2].set(deformation)


def _cofactor_3x3(matrix: Array) -> Array:
    """Exact polynomial cofactor ``det(F) * F^{-T}`` defined even at ``det(F) <= 0``."""
    c0 = jnp.cross(matrix[:, 1], matrix[:, 2])
    c1 = jnp.cross(matrix[:, 2], matrix[:, 0])
    c2 = jnp.cross(matrix[:, 0], matrix[:, 1])
    return jnp.stack((c0, c1, c2), axis=1)


def _signed_polar_2x2(matrix: Array) -> tuple[Array, Array, Array]:
    """Exact closest proper rotation ``R in SO(2)`` minimizing ``||F - R||_F^2``.

    Valid for both proper (``det(F) > 0``) and inverted (``det(F) <= 0``) 2x2
    frames without reflection or spurious out-of-plane energy. Smooth everywhere
    away from exact reflections with equal singular values (``sigma_1 + sigma_2 = 0``).
    """
    dtype = matrix.dtype
    a = matrix[0, 0] + matrix[1, 1]
    b = matrix[1, 0] - matrix[0, 1]
    r_sq = a * a + b * b
    pos = r_sq > 0.0
    r = jnp.sqrt(jnp.where(pos, r_sq, jnp.ones_like(r_sq)))
    c = jnp.where(pos, a / r, jnp.asarray(1.0, dtype=dtype))
    s = jnp.where(pos, b / r, jnp.asarray(0.0, dtype=dtype))
    rotation = jnp.stack((jnp.stack((c, -s)), jnp.stack((s, c))))
    det = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    proper = (det > 0.0) & pos
    return rotation, det, proper


@jax.custom_jvp
def _signed_svd_rotation_3x3(matrix: Array) -> Array:
    """Proper rotation ``R in SO(3)`` from signed 3x3 SVD, valid even for ``det(F) <= 0``."""
    u, _, vt = jnp.linalg.svd(matrix, full_matrices=False)
    det_u = determinant_small_linear(_SOLVE3, u)
    det_vt = determinant_small_linear(_SOLVE3, vt)
    sign = jnp.where(det_u * det_vt < 0.0, -1.0, 1.0).astype(matrix.dtype)
    u_proper = u.at[:, 2].multiply(sign)
    return u_proper @ vt


@_signed_svd_rotation_3x3.defjvp
def _signed_svd_rotation_3x3_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    """Analytic Sylvester tangent ``(tr(S) I - S) omega = vee(R^T dF - dF^T R)``.

    Nonsingular whenever ``sigma_i + sigma_j != 0`` for all ``i != j``,
    including inverted repeated positive singular values such as ``(1, 1, -0.5)``.
    """
    (matrix,), (matrix_tangent,) = primals, tangents
    rotation = _signed_svd_rotation_3x3(matrix)
    stretch = rotation.T @ matrix
    stretch = 0.5 * (stretch + stretch.T)
    operator = jnp.trace(stretch) * jnp.eye(3, dtype=matrix.dtype) - stretch
    local = rotation.T @ matrix_tangent
    axial = jnp.stack(
        (
            local[2, 1] - local[1, 2],
            local[0, 2] - local[2, 0],
            local[1, 0] - local[0, 1],
        )
    )

    def _solve_sylvester(matvec: Callable[[Array], Array], rhs: Array) -> Array:
        del matvec
        solved = solve_small_linear(_SOLVE3, operator, rhs)
        return jnp.where(solved.successful, solved.value, jnp.nan)

    omega = jax.lax.custom_linear_solve(
        lambda vector: operator @ vector,
        axial,
        _solve_sylvester,
        symmetric=True,
    )
    generator = jnp.cross(omega, jnp.eye(3, dtype=omega.dtype)).T
    return rotation, rotation @ generator


@final
class NonAssociativeCamClayParameters(StrictModule, NonTrainableState):
    """Finite-strain Hencky NACC snow/foam parameters with ``p_0 < 0.5 * kappa`` guard."""

    shear_modulus: Array
    bulk_modulus: Array
    critical_state_slope: Array
    tensile_cap_ratio: Array
    hardening_factor: Array
    initial_consolidation_pressure: Array
    non_associative_coupling: Array

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        critical_state_slope: ArrayLike,
        tensile_cap_ratio: ArrayLike,
        hardening_factor: ArrayLike,
        initial_consolidation_pressure: ArrayLike,
        /,
        *,
        non_associative_coupling: ArrayLike = 1.0,
    ) -> None:
        mu = _scalar_real(shear_modulus, "shear_modulus")
        kappa = _scalar_real(bulk_modulus, "bulk_modulus")
        slope = _scalar_real(critical_state_slope, "critical_state_slope")
        beta = _scalar_real(tensile_cap_ratio, "tensile_cap_ratio")
        xi = _scalar_real(hardening_factor, "hardening_factor")
        p0 = _scalar_real(
            initial_consolidation_pressure, "initial_consolidation_pressure"
        )
        coupling = _scalar_real(non_associative_coupling, "non_associative_coupling")
        mu, kappa, slope, beta, xi, p0, coupling = _validate_admissible(
            (mu, kappa, slope, beta, xi, p0, coupling),
            (mu <= 0.0)
            | (kappa <= 0.0)
            | (slope <= 0.0)
            | (beta < 0.0)
            | (xi < 0.0)
            | (p0 <= 0.0)
            | (coupling < 0.0),
            "NACC material parameters are inadmissible.",
        )
        p0, kappa = _validate_admissible(
            (p0, kappa),
            p0 >= 0.5 * kappa,
            "NACC requires initial_consolidation_pressure < 0.5 * bulk_modulus.",
        )
        self.shear_modulus = mu
        self.bulk_modulus = kappa
        self.critical_state_slope = slope
        self.tensile_cap_ratio = beta
        self.hardening_factor = xi
        self.initial_consolidation_pressure = p0
        self.non_associative_coupling = coupling


def _nacc_yield(
    stress: Array, parameters: NonAssociativeCamClayParameters, scalars: Array
) -> Array:
    dtype = stress.dtype
    p = -jnp.trace(stress, axis1=-2, axis2=-1) / 3.0
    identity = jnp.broadcast_to(jnp.eye(3, dtype=dtype), stress.shape)
    s = stress + p[..., None, None] * identity
    q_sq = 1.5 * jnp.sum(s * s, axis=(-2, -1))
    alpha = scalars[..., 0]
    p0 = parameters.initial_consolidation_pressure.astype(dtype) * jnp.exp(
        jnp.clip(parameters.hardening_factor.astype(dtype) * alpha, -40.0, 40.0)
    )
    beta = parameters.tensile_cap_ratio.astype(dtype)
    slope = parameters.critical_state_slope.astype(dtype)
    return q_sq / (slope * slope) + (p + beta * p0) * (p - p0)


def _nacc_principal_map(
    eigenvalues: Array,
    data: tuple[NonAssociativeCamClayParameters, Array],
) -> tuple[Array, dict[str, Array]]:
    """Zero-iteration closed-form NACC elliptic return in principal Hencky space."""
    parameters, scalars = data
    dtype = eigenvalues.dtype
    mu = parameters.shear_modulus.astype(dtype)
    kappa = parameters.bulk_modulus.astype(dtype)
    slope = parameters.critical_state_slope.astype(dtype)
    beta = parameters.tensile_cap_ratio.astype(dtype)
    xi = parameters.hardening_factor.astype(dtype)
    p0_init = parameters.initial_consolidation_pressure.astype(dtype)
    coupling = parameters.non_associative_coupling.astype(dtype)

    alpha = scalars[0]
    p0 = p0_init * jnp.exp(jnp.clip(xi * alpha, -40.0, 40.0))
    p0_admissible = jnp.isfinite(p0) & (p0 > 0.0) & (p0 < 0.5 * kappa)
    safe_p0 = jnp.where(p0_admissible, p0, 0.25 * kappa)

    _, _, p_tr, q_tr, s_tr = principal_trial(eigenvalues, mu, kappa)
    f_tr = (q_tr / slope) ** 2 + (p_tr + beta * safe_p0) * (p_tr - safe_p0)
    zero = jnp.zeros_like(p_tr)

    in_cap_range = (p_tr >= -beta * safe_p0) & (p_tr <= safe_p0)
    is_elastic = in_cap_range & (f_tr <= 0.0)
    is_comp_apex = p_tr > safe_p0
    is_tens_apex = p_tr < -beta * safe_p0

    # Branch 3: exact closed-form elliptic projection at fixed pressure p = p_tr.
    radicand = jnp.maximum((p_tr + beta * safe_p0) * (safe_p0 - p_tr), zero)
    q_ellipse = slope * jnp.sqrt(jnp.where(radicand > 0.0, radicand, 1.0))
    q_ellipse = jnp.where(radicand > 0.0, q_ellipse, zero)
    dg_q = jnp.maximum(q_tr - q_ellipse, zero) / (3.0 * mu)
    p_center = 0.5 * (1.0 - beta) * safe_p0
    p_half = 0.5 * (1.0 + beta) * safe_p0
    d_alpha_ellipse = coupling * dg_q * (p_tr - p_center) / p_half

    p_new = jnp.where(
        is_elastic,
        p_tr,
        jnp.where(
            is_comp_apex,
            safe_p0,
            jnp.where(is_tens_apex, -beta * safe_p0, p_tr),
        ),
    )
    q_new = jnp.where(
        is_elastic,
        q_tr,
        jnp.where(is_comp_apex | is_tens_apex, zero, q_ellipse),
    )
    d_alpha = jnp.where(
        is_elastic,
        zero,
        jnp.where(
            is_comp_apex,
            (p_tr - safe_p0) / kappa,
            jnp.where(is_tens_apex, (p_tr + beta * safe_p0) / kappa, d_alpha_ellipse),
        ),
    )
    branch = jnp.where(
        is_elastic,
        0,
        jnp.where(is_comp_apex, 1, jnp.where(is_tens_apex, 2, 3)),
    ).astype(jnp.int32)

    alpha_next = alpha + d_alpha
    p0_next = p0_init * jnp.exp(jnp.clip(xi * alpha_next, -40.0, 40.0))
    p0_next_admissible = jnp.isfinite(p0_next) & (p0_next > 0.0) & (p0_next < 0.5 * kappa)

    pos_q = q_tr > 0.0
    ratio = jnp.where(pos_q, q_new / jnp.where(pos_q, q_tr, 1.0), 1.0)
    tau = ratio * s_tr - p_new
    corrected = elastic_principal_metric(tau, mu, kappa)
    energy = (q_new * q_new) / (6.0 * mu) + (p_new * p_new) / (2.0 * kappa)
    dissipation = (
        q_new * jnp.maximum(q_tr - q_new, zero) / (3.0 * mu)
        + p_new * (p_tr - p_new) / kappa
    )
    yield_residual = (q_new / slope) ** 2 + (p_new + beta * safe_p0) * (p_new - safe_p0)
    scale = jnp.maximum(safe_p0, jnp.maximum(jnp.abs(p_tr), q_tr))
    tol = jnp.maximum(1.0e-10, 64.0 * jnp.finfo(dtype).eps) * (scale * scale + 1.0)
    successful = (
        p0_admissible
        & p0_next_admissible
        & jnp.isfinite(yield_residual)
        & (yield_residual <= tol)
    )
    strict_branch = (
        (jnp.abs(f_tr) > tol)
        & (jnp.abs(p_tr - safe_p0) > 1.0e-10 * scale)
        & (jnp.abs(p_tr + beta * safe_p0) > 1.0e-10 * scale)
    )
    return jnp.stack((tau, corrected)), {
        "scalars": alpha_next[None],
        "successful": successful,
        "branch_code": branch,
        "strict_branch": strict_branch,
        "energy": energy,
        "dissipation": jnp.maximum(dissipation, zero),
        "yield_residual": yield_residual,
        "plastic_multiplier": jnp.where(is_elastic, zero, dg_q + jnp.abs(d_alpha)),
        "consolidation_pressure": p0_next,
        "p0_admissible": p0_admissible & p0_next_admissible,
        "consolidation_jacobian_margin": 1.0 - 2.0 * p0_next / kappa,
        "mean_pressure": p_new,
        "equivalent_stress": q_new,
    }


@final
class NonAssociativeCamClayMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Finite-strain Hencky Non-Associative Cam-Clay (NACC) for snow and foams."""

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (7,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "non-associative-cam-clay-mpm",
                "elasticity": "hencky",
                "return": "closed-form-elliptic-zero-iteration",
                "guard": "p0-lt-half-kappa",
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return initialize_metric_state(batch_shape, dtype, scalars=(0.0,))

    @checked
    def initialize_state_from_stress(
        self,
        kirchhoff_stress: ArrayLike,
        parameters: NonAssociativeCamClayParameters,
        /,
        *,
        hardening_alpha: ArrayLike = 0.0,
    ) -> PrestressedMaterialState:
        stress = jnp.asarray(kirchhoff_stress)
        alpha = jnp.broadcast_to(
            jnp.asarray(hardening_alpha, dtype=stress.dtype), stress.shape[:-2]
        )
        result = initialize_state_from_stress(
            stress, parameters, alpha[..., None], _nacc_yield
        )
        p0 = parameters.initial_consolidation_pressure.astype(stress.dtype) * jnp.exp(
            jnp.clip(
                parameters.hardening_factor.astype(stress.dtype) * alpha, -40.0, 40.0
            )
        )
        p0_ok = (p0 > 0.0) & (p0 < 0.5 * parameters.bulk_modulus.astype(stress.dtype))
        return PrestressedMaterialState(
            result.state, result.admissible & p0_ok, result.yield_value
        )

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: NonAssociativeCamClayParameters,
        step_size: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        return evaluate_principal_point(
            deformation,
            history,
            density,
            parameters,
            _nacc_principal_map,
            function_id="nacc-hencky-closed-form",
            step_size=step_size,
            wave_modulus=parameters.bulk_modulus + 4.0 * parameters.shear_modulus / 3.0,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: NonAssociativeCamClayParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("NACC deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (7,):
            raise ValueError("NACC state must have seven entries per point.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        outputs = jax.vmap(lambda f, h, rho: self._point(f, h, rho, parameters, dt))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 7)),
            density.reshape((-1,)),
        )
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            state.reshape(shape + (7,)),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                name: value.reshape(shape) for name, value in diagnostics.items()
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: NonAssociativeCamClayParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, rho: Array) -> Array:
            return self._point(f, h, rho, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 7)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.diagnostics["tangent_successful"] & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


@final
class FixedCorotatedParameters(StrictModule, NonTrainableState):
    """Lame parameters for Fixed-Corotated hyperelasticity."""

    shear_modulus: Array
    lame_lambda: Array

    def __init__(self, shear_modulus: ArrayLike, lame_lambda: ArrayLike, /) -> None:
        mu = _scalar_real(shear_modulus, "shear_modulus")
        lam = _scalar_real(lame_lambda, "lame_lambda")
        mu, lam = _validate_admissible(
            (mu, lam),
            (mu <= 0.0) | (lam < 0.0),
            "Fixed-Corotated parameters require mu > 0 and lambda >= 0.",
        )
        self.shear_modulus = mu
        self.lame_lambda = lam

    @classmethod
    def from_young_poisson(
        cls, young_modulus: ArrayLike, poisson_ratio: ArrayLike, /
    ) -> FixedCorotatedParameters:
        e = _scalar_real(young_modulus, "young_modulus")
        nu = _scalar_real(poisson_ratio, "poisson_ratio")
        e, nu = _validate_admissible(
            (e, nu),
            (e <= 0.0) | (nu < 0.0) | (nu >= 0.5),
            "Young modulus > 0 and Poisson ratio in [0, 0.5) required.",
        )
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return cls(mu, lam)


@final
class FixedCorotatedMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Fixed-corotated hyperelasticity smooth through large rotations and inversion.

    ``Psi = mu * ||F - R||_F^2 + 0.5 * lambda * (J - 1)^2``
    ``P = 2 * mu * (F - R) + lambda * (J - 1) * cof(F)``
    Uses native ``polar_rotation3`` (exact smooth JVP on proper frames, including
    ``F = I``) and signed 3x3 SVD fallback when ``det(F) <= 0`` so inverted states
    produce finite, restoring First Piola-Kirchhoff stresses.
    """

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self, dimension: int = 3, /) -> None:
        dim = int(dimension)
        if dim not in (2, 3):
            raise ValueError("Fixed-Corotated MPM supports dimensions 2 and 3.")
        self.dimension = dim
        self.kinematics = "plane_strain" if dim == 2 else "three_dimensional"
        self.state_shape = (0,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=False,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=False,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "fixed-corotated-mpm",
                "dimension": dim,
                "rotation": "polar3-with-signed-svd-inversion-fallback",
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        return jnp.empty(tuple(batch_shape) + (0,), dtype=dtype)

    def _point(
        self,
        deformation: Array,
        density: Array,
        parameters: FixedCorotatedParameters,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        dtype = deformation.dtype
        mu = parameters.shear_modulus.astype(dtype)
        lam = parameters.lame_lambda.astype(dtype)
        if self.dimension == 2:
            finite_f = jnp.all(jnp.isfinite(deformation))
            safe_f = jnp.where(finite_f, deformation, jnp.eye(2, dtype=dtype))
            rotation, jac, proper = _signed_polar_2x2(safe_f)
            cof = jnp.stack(
                (
                    jnp.stack((safe_f[1, 1], -safe_f[1, 0])),
                    jnp.stack((-safe_f[0, 1], safe_f[0, 0])),
                )
            )
            diff = safe_f - rotation
            energy = mu * jnp.sum(diff * diff) + 0.5 * lam * (jac - 1.0) ** 2
            piola = 2.0 * mu * diff + lam * (jac - 1.0) * cof
        else:
            identity = jnp.eye(3, dtype=dtype)
            finite_f = jnp.all(jnp.isfinite(deformation))
            safe_f = jnp.where(finite_f, deformation, identity)
            polar_probe = polar_rotation3(jax.lax.stop_gradient(safe_f))
            proper = polar_probe.successful
            # Keep unselected branch operand proper so both forward- and reverse-mode
            # AD stay NaN-free under vmap across mixed proper and inverted frames.
            rotation = jax.lax.cond(
                proper,
                lambda m: polar_rotation3(jnp.where(proper, m, identity)).value,
                lambda m: _signed_svd_rotation_3x3(jnp.where(~proper, m, identity)),
                safe_f,
            )
            jac = determinant_small_linear(_SOLVE3, safe_f)
            cof = _cofactor_3x3(safe_f)
            diff = safe_f - rotation
            energy = mu * jnp.sum(diff * diff) + 0.5 * lam * (jac - 1.0) ** 2
            piola = 2.0 * mu * diff + lam * (jac - 1.0) * cof
        valid_rho = jnp.isfinite(density) & (density > 0.0)
        speed = jnp.sqrt((lam + 2.0 * mu) / jnp.where(valid_rho, density, 1.0))
        valid = (
            finite_f
            & valid_rho
            & jnp.all(jnp.isfinite(piola))
            & jnp.isfinite(energy)
            & jnp.isfinite(speed)
        )
        return (
            jnp.where(valid, piola, jnp.zeros_like(piola)),
            jnp.where(valid, energy, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, speed, jnp.zeros((), dtype=dtype)),
            jac,
            proper,
            valid,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: FixedCorotatedParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time, step_size
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (self.dimension, self.dimension):
            raise ValueError("Fixed-Corotated deformation dimension mismatch.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + (0,):
            raise ValueError("Fixed-Corotated committed_state must have width 0.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        piola, energy, speed, jac, proper, valid = jax.vmap(
            lambda f, rho: self._point(f, rho, parameters)
        )(
            deformation.reshape((-1, self.dimension, self.dimension)),
            density.reshape((-1,)),
        )
        return MPMConstitutiveResponse(
            piola.reshape(shape + (self.dimension, self.dimension)),
            history,
            energy.reshape(shape),
            speed.reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                "determinant": jac.reshape(shape),
                "polar_proper": proper.reshape(shape),
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: FixedCorotatedParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )

        def point_stress(f: Array, rho: Array) -> Array:
            return self._point(f, rho, parameters)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, self.dimension, self.dimension)),
            density.reshape((-1,)),
        ).reshape(
            shape + (self.dimension, self.dimension, self.dimension, self.dimension)
        )
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


def _fluid_kinematics_3d(
    f3: Array, f_prev3: Array, dt: Array
) -> tuple[Array, Array, Array, Array]:
    """Compute objective ``(J, dev(D), gamma_dot, valid)`` from ``F`` and ``F_prev``.

    Uses the frame-objective spatial Hencky rate of deformation
    ``D = 0.5 * log(dF @ dF^T) / dt``, which transforms covariantly
    ``D(Q F, Q_0 F_prev) = Q D(F, F_prev) Q^T`` and vanishes identically for
    all rigid rotations ``dF in SO(3)``.
    """
    dtype = f3.dtype
    identity = jnp.eye(3, dtype=dtype)
    kin_cur = solve_small_linear(_SOLVE3, f3, jnp.zeros_like(f3))
    rel_solve = solve_small_linear(_SOLVE3, f_prev3.T, f3.T)
    df = rel_solve.value.T
    rel_ok = rel_solve.successful & (rel_solve.determinant > 0.0)
    log_b = hermitian_log(jnp.where(rel_ok, df @ df.T, identity), tolerance=0.0)
    safe_dt = jnp.where(dt > 0.0, dt, jnp.ones_like(dt))
    rate_def = jnp.where(dt > 0.0, 0.5 * log_b.value / safe_dt, jnp.zeros_like(f3))
    dev_d = rate_def - (jnp.trace(rate_def) / 3.0) * identity
    sq_rate = 2.0 * jnp.sum(dev_d * dev_d)
    pos = sq_rate > 0.0
    gamma_dot = jnp.where(pos, jnp.sqrt(jnp.where(pos, sq_rate, 1.0)), 0.0)
    valid = (
        kin_cur.successful
        & (kin_cur.determinant > 0.0)
        & rel_ok
        & log_b.valid
        & jnp.isfinite(dt)
        & (dt >= 0.0)
    )
    return kin_cur.determinant, dev_d, gamma_dot, valid


@final
class TaitFluidParameters(StrictModule, NonTrainableState):
    """Weakly compressible Tait EOS ``p = B ((1/J)^gamma - 1)`` + viscosity."""

    bulk_modulus: Array
    gamma: Array
    viscosity: Array
    minimum_pressure: Array | None

    def __init__(
        self,
        bulk_modulus: ArrayLike,
        gamma: ArrayLike = 7.0,
        viscosity: ArrayLike = 1.0e-3,
        /,
        *,
        minimum_pressure: ArrayLike | None = None,
    ) -> None:
        b = _scalar_real(bulk_modulus, "bulk_modulus")
        g = _scalar_real(gamma, "gamma")
        mu = _scalar_real(viscosity, "viscosity")
        b, g, mu = _validate_admissible(
            (b, g, mu),
            (b <= 0.0) | (g < 1.0) | (mu < 0.0),
            "Tait fluid parameters are inadmissible.",
        )
        p_min = (
            None
            if minimum_pressure is None
            else _validate_admissible(
                (p_val := _scalar_real(minimum_pressure, "minimum_pressure")),
                p_val > 0.0,
                "Tait fluid minimum_pressure must be non-positive.",
            )
        )
        self.bulk_modulus = b
        self.gamma = g
        self.viscosity = mu
        self.minimum_pressure = p_min


@final
class TaitFluidMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Weakly compressible MPM fluid with Tait EOS and Newtonian deviatoric stress."""

    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(self, dimension: int = 3, /) -> None:
        dim = int(dimension)
        if dim not in (2, 3):
            raise ValueError("Tait fluid MPM supports dimensions 2 and 3.")
        self.dimension = dim
        self.kinematics = "plane_strain" if dim == 2 else "three_dimensional"
        self.state_shape = (dim * dim,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {"kind": "tait-fluid-mpm", "dimension": dim, "eos": "tait"}
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        initial = jnp.eye(self.dimension, dtype=dtype).reshape((-1,))
        return jnp.broadcast_to(initial, tuple(batch_shape) + self.state_shape)

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: TaitFluidParameters,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        dtype = deformation.dtype
        f3 = _embed_3d(deformation, self.dimension)
        f_prev3 = _embed_3d(
            history.reshape((self.dimension, self.dimension)), self.dimension
        )
        jac, dev_d, gamma_dot, kin_ok = _fluid_kinematics_3d(f3, f_prev3, dt)
        safe_jac = jnp.where(kin_ok, jac, jnp.ones_like(jac))
        b = parameters.bulk_modulus.astype(dtype)
        g = parameters.gamma.astype(dtype)
        mu = parameters.viscosity.astype(dtype)
        p_raw = b * ((1.0 / safe_jac) ** g - 1.0)
        p = (
            p_raw
            if parameters.minimum_pressure is None
            else jnp.maximum(p_raw, parameters.minimum_pressure.astype(dtype))
        )
        sigma = -p * jnp.eye(3, dtype=dtype) + 2.0 * mu * dev_d
        tau = safe_jac * sigma
        stress_solve = solve_small_linear(_SOLVE3, f3, tau.T)
        piola = stress_solve.value.T[: self.dimension, : self.dimension]
        energy = jnp.where(
            jnp.abs(g - 1.0) > 1.0e-8,
            b
            * (
                (safe_jac ** (1.0 - g) - 1.0)
                / jnp.where(jnp.abs(g - 1.0) > 1.0e-8, g - 1.0, 1.0)
                + safe_jac
                - 1.0
            ),
            b * (safe_jac - 1.0 - jnp.log(safe_jac)),
        )
        dissipation = safe_jac * mu * gamma_dot * gamma_dot * jnp.maximum(dt, 0.0)
        valid_rho = jnp.isfinite(density) & (density > 0.0)
        c_sq = b * g / jnp.where(valid_rho, density, 1.0) * (safe_jac ** (1.0 - g))
        c_pos = c_sq > 0.0
        speed = jnp.where(c_pos, jnp.sqrt(jnp.where(c_pos, c_sq, 1.0)), 0.0)
        valid = (
            kin_ok
            & valid_rho
            & stress_solve.successful
            & jnp.all(jnp.isfinite(piola))
            & jnp.isfinite(energy)
            & jnp.isfinite(speed)
        )
        next_history = deformation.reshape((-1,))
        return (
            jnp.where(valid, piola, jnp.zeros_like(piola)),
            jnp.where(valid, next_history, history),
            jnp.where(valid, energy, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, speed, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, dissipation, jnp.zeros((), dtype=dtype)),
            p,
            gamma_dot,
            valid,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: TaitFluidParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (self.dimension, self.dimension):
            raise ValueError("Tait fluid deformation dimension mismatch.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + self.state_shape:
            raise ValueError("Tait fluid history shape mismatch.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        piola, next_h, energy, speed, dissipation, pressure, gamma_dot, valid = jax.vmap(
            lambda f, h, rho: self._point(f, h, rho, parameters, dt)
        )(
            deformation.reshape((-1, self.dimension, self.dimension)),
            history.reshape((-1, self.dimension * self.dimension)),
            density.reshape((-1,)),
        )
        return MPMConstitutiveResponse(
            piola.reshape(shape + (self.dimension, self.dimension)),
            next_h.reshape(shape + self.state_shape),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                "pressure": pressure.reshape(shape),
                "shear_rate": gamma_dot.reshape(shape),
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: TaitFluidParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, rho: Array) -> Array:
            return self._point(f, h, rho, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, self.dimension, self.dimension)),
            history.reshape((-1, self.dimension * self.dimension)),
            density.reshape((-1,)),
        ).reshape(
            shape + (self.dimension, self.dimension, self.dimension, self.dimension)
        )
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


@final
class GeneralizedNewtonianMPMParameters(StrictModule, NonTrainableState):
    """Volumetric bulk penalty EOS parameters for Generalized-Newtonian MPM fluid."""

    bulk_modulus: Array
    eos_gamma: Array

    def __init__(self, bulk_modulus: ArrayLike, eos_gamma: ArrayLike = 1.0, /) -> None:
        k = _scalar_real(bulk_modulus, "bulk_modulus")
        g = _scalar_real(eos_gamma, "eos_gamma")
        k, g = _validate_admissible(
            (k, g),
            (k <= 0.0) | (g < 1.0),
            "Generalized-Newtonian MPM bulk parameters are invalid.",
        )
        self.bulk_modulus = k
        self.eos_gamma = g


@final
class GeneralizedNewtonianMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Non-Newtonian MPM fluid delegating apparent viscosity to ``GeneralizedNewtonianLaw``."""

    rheology: GeneralizedNewtonianLaw
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        rheology: GeneralizedNewtonianLaw,
        /,
        *,
        dimension: int = 3,
    ) -> None:
        dim = int(dimension)
        if dim not in (2, 3):
            raise ValueError("Generalized-Newtonian MPM supports dimensions 2 and 3.")
        self.rheology = rheology
        self.dimension = dim
        self.kinematics = "plane_strain" if dim == 2 else "three_dimensional"
        self.state_shape = (dim * dim,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "generalized-newtonian-mpm",
                "dimension": dim,
                "rheology": rheology.law_id,
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        initial = jnp.eye(self.dimension, dtype=dtype).reshape((-1,))
        return jnp.broadcast_to(initial, tuple(batch_shape) + self.state_shape)

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: GeneralizedNewtonianMPMParameters,
        dt: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        dtype = deformation.dtype
        f3 = _embed_3d(deformation, self.dimension)
        f_prev3 = _embed_3d(
            history.reshape((self.dimension, self.dimension)), self.dimension
        )
        jac, dev_d, gamma_dot, kin_ok = _fluid_kinematics_3d(f3, f_prev3, dt)
        safe_jac = jnp.where(kin_ok, jac, jnp.ones_like(jac))
        k = parameters.bulk_modulus.astype(dtype)
        g = parameters.eos_gamma.astype(dtype)
        p = (k / g) * ((1.0 / safe_jac) ** g - 1.0)
        rheo_eval = self.rheology.viscosity(gamma_dot)
        mu_eff = jnp.where(
            rheo_eval.successful, rheo_eval.viscosity_pa_s.astype(dtype), 0.0
        )
        sigma = -p * jnp.eye(3, dtype=dtype) + 2.0 * mu_eff * dev_d
        tau = safe_jac * sigma
        stress_solve = solve_small_linear(_SOLVE3, f3, tau.T)
        piola = stress_solve.value.T[: self.dimension, : self.dimension]
        b_eff = k / g
        energy = jnp.where(
            jnp.abs(g - 1.0) > 1.0e-8,
            b_eff
            * (
                (safe_jac ** (1.0 - g) - 1.0)
                / jnp.where(jnp.abs(g - 1.0) > 1.0e-8, g - 1.0, 1.0)
                + safe_jac
                - 1.0
            ),
            b_eff * (safe_jac - 1.0 - jnp.log(safe_jac)),
        )
        dissipation = safe_jac * mu_eff * gamma_dot * gamma_dot * jnp.maximum(dt, 0.0)
        valid_rho = jnp.isfinite(density) & (density > 0.0)
        c_sq = k / jnp.where(valid_rho, density, 1.0) * (safe_jac ** (1.0 - g))
        c_pos = c_sq > 0.0
        speed = jnp.where(c_pos, jnp.sqrt(jnp.where(c_pos, c_sq, 1.0)), 0.0)
        valid = (
            kin_ok
            & rheo_eval.successful
            & valid_rho
            & stress_solve.successful
            & jnp.all(jnp.isfinite(piola))
            & jnp.isfinite(energy)
            & jnp.isfinite(speed)
        )
        next_history = deformation.reshape((-1,))
        return (
            jnp.where(valid, piola, jnp.zeros_like(piola)),
            jnp.where(valid, next_history, history),
            jnp.where(valid, energy, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, speed, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, dissipation, jnp.zeros((), dtype=dtype)),
            p,
            gamma_dot,
            mu_eff,
            valid,
        )

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: GeneralizedNewtonianMPMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (self.dimension, self.dimension):
            raise ValueError("Generalized-Newtonian MPM deformation dimension mismatch.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != shape + self.state_shape:
            raise ValueError("Generalized-Newtonian MPM history shape mismatch.")
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        (
            piola,
            next_h,
            energy,
            speed,
            dissipation,
            pressure,
            gamma_dot,
            mu_eff,
            valid,
        ) = jax.vmap(lambda f, h, rho: self._point(f, h, rho, parameters, dt))(
            deformation.reshape((-1, self.dimension, self.dimension)),
            history.reshape((-1, self.dimension * self.dimension)),
            density.reshape((-1,)),
        )
        return MPMConstitutiveResponse(
            piola.reshape(shape + (self.dimension, self.dimension)),
            next_h.reshape(shape + self.state_shape),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            successful=valid.reshape(shape),
            admissible=valid.reshape(shape),
            diagnostics={
                "pressure": pressure.reshape(shape),
                "shear_rate": gamma_dot.reshape(shape),
                "apparent_viscosity": mu_eff.reshape(shape),
            },
        )

    @checked
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: GeneralizedNewtonianMPMParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        def point_stress(f: Array, h: Array, rho: Array) -> Array:
            return self._point(f, h, rho, parameters, dt)[0]

        tangent = jax.vmap(jax.jacfwd(point_stress))(
            deformation.reshape((-1, self.dimension, self.dimension)),
            history.reshape((-1, self.dimension * self.dimension)),
            density.reshape((-1,)),
        ).reshape(
            shape + (self.dimension, self.dimension, self.dimension, self.dimension)
        )
        successful = response.successful & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


__all__ = [
    "FixedCorotatedMPMConstitutivePlan",
    "FixedCorotatedParameters",
    "GeneralizedNewtonianMPMConstitutivePlan",
    "GeneralizedNewtonianMPMParameters",
    "NonAssociativeCamClayMPMConstitutivePlan",
    "NonAssociativeCamClayParameters",
    "TaitFluidMPMConstitutivePlan",
    "TaitFluidParameters",
]
