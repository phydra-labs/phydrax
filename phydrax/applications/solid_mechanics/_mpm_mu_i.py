# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Multiplicative Hencky elastic–viscoplastic granular material.

Dunatunga & Kamrin (2015), JFM 779:483–513, doi:10.1017/jfm.2015.383,
https://arxiv.org/abs/1411.5447, Eqs. (2.6), (2.10)–(2.13), (3.12)–(3.13).
Their shear norm is t = sqrt(s:s/2) = q/sqrt(3), not the von Mises q.
Their rate is r = sqrt(2 Dp:Dp). Thus t_tr-G dt r = p mu(I), with
Dp = r s/(2 t), and I = r d sqrt(rho_s/p_cauchy). For Kirchhoff stress,
p_cauchy=p/J while t and p in the return residual are Kirchhoff quantities.
The returned Hencky deviator is scaled by t/t_tr, preserving elastic volume
and hence det(B_e) on connected branches. Plastic work is t dt r >= 0.

This is the finite-strain Hencky realization requested by the material contract,
not the paper's Jaumann hypoelastic update or density equation of state.
At p_tr <= 0 the corrected B_e is identity and stress-free; all trial elastic
energy is released as dissipation. No hidden critical-density parameter is used.
The principal map is permutation equivariant; all diagnostics are invariant.
"""

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._trainable import NonTrainableState
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...linalg import hermitian_exp, SmallLinearSolvePlan, solve_small_linear
from ...nonlinear import LocalRootPlan
from ...rheology import MuILaw, MuIParameters
from ...typing import checked, parse
from ._principal_hencky import (
    elastic_principal_metric,
    evaluate_elastic_metric_point,
    pack_metric,
    PrestressedMaterialState,
    principal_trial,
    unpack_metric,
)


MuIMPMRegularizationKind: TypeAlias = Literal["jop", "barker-gray-2017"]

_JOP = MuILaw(regularization="none")
_BARKER_GRAY = MuILaw(regularization="barker-gray-2017")
# Under simple shear, the globally scaled determinant decays as gamma^-3,
# while the solve condition grows only as gamma^2. Retain the native dtype
# singularity floor and condition limit without the default early cutoff.
_SOLVE = SmallLinearSolvePlan(3, singular_tolerance=1.0e-15)
_BARKER_ROOT_F64 = LocalRootPlan(
    maximum_steps=8,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="mu-i-mpm-barker-gray-return-f64",
)
_BARKER_ROOT_F32 = LocalRootPlan(
    maximum_steps=8,
    tolerance=1.0e-5,
    minimum_derivative=1.0e-12,
    plan_id="mu-i-mpm-barker-gray-return-f32",
)


def _hadamard_margin_from_ratio(ratio: Array, mu: Array) -> Array:
    """Incompressible 2-D Hadamard margin ``-(4 r^2 - 4 r + mu^2 (1 - r/2)^2)``."""
    return -(4.0 * ratio * ratio - 4.0 * ratio + mu * mu * (1.0 - 0.5 * ratio) ** 2)


def _hadamard_margin(inertial: Array, mu: Array, slope: Array) -> Array:
    """Incompressible 2-D Hadamard margin ``-(4 r^2 - 4 r + mu^2 (1 - r/2)^2)``."""
    safe_mu = jnp.where(mu > 0.0, mu, jnp.ones_like(mu))
    ratio = inertial * slope / safe_mu
    return jnp.where(mu > 0.0, _hadamard_margin_from_ratio(ratio, mu), jnp.zeros_like(mu))


def _jop_flow_return(
    trial_t: Array,
    pressure: Array,
    excess: Array,
    physical_pressure: Array,
    parameters: MuIParameters,
    shear: Array,
    step: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Exact closed-form Citardauq root of Dunatunga & Kamrin (2015) Eq. (3.15).

    Solves ``t^2 - B t + H = 0`` where ``B = p mu_2 + t_tr + alpha`` and
    ``H = p mu_2 t_tr + p mu_s alpha`` using the cancellation-free sum-of-squares
    discriminant and Citardauq formula ``t = 2 H / (B + sqrt(Delta))`` together
    with a matched cancellation-free formula for ``u = t_tr - t = G dt r``.
    """
    dtype = pressure.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    alpha = (
        parameters.I_0
        * shear
        * step
        / (parameters.grain_diameter_m * jnp.sqrt(parameters.grain_density_kg_m3))
        * jnp.sqrt(physical_pressure)
    )
    p_mu_2 = pressure * parameters.mu_2
    p_mu_s = pressure * parameters.mu_s
    # Homogeneous degree-1 rescaling prevents float32 overflow/underflow without
    # altering derivatives of the returned stress or plastic shear rate.
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.maximum(trial_t, p_mu_2), alpha))
    t_tr = trial_t / scale
    p2 = p_mu_2 / scale
    ps = p_mu_s / scale
    a = alpha / scale
    e = excess / scale

    b = p2 + t_tr + a
    h = p2 * t_tr + ps * a
    # Algebraically identical to b^2 - 4 h, with strictly positive terms on flow.
    discriminant = (t_tr - p2) ** 2 + a * a + 2.0 * a * (e + (p2 - ps))
    sqrt_discriminant = jnp.sqrt(discriminant)
    returned_t = scale * (2.0 * h / (b + sqrt_discriminant))

    # Cancellation-free stress drop u = t_tr - t solving u^2 + s u - a e = 0.
    s = a + p2 - t_tr
    s_positive = jnp.maximum(s, jnp.zeros_like(s))
    drop_scaled = jnp.where(
        s >= 0.0,
        2.0 * a * e / (s_positive + sqrt_discriminant),
        0.5 * (-s + sqrt_discriminant),
    )
    stress_drop = scale * drop_scaled
    rate = stress_drop / (shear * step)

    inertial = (
        rate
        * parameters.grain_diameter_m
        * jnp.sqrt(parameters.grain_density_kg_m3 / physical_pressure)
    )
    delta_mu = parameters.mu_2 - parameters.mu_s
    denom_i = parameters.I_0 + inertial
    mu = parameters.mu_s + delta_mu * inertial / denom_i
    slope_i = delta_mu * parameters.I_0 / (denom_i * denom_i)
    # Subtract the shared p * mu_s analytically so residual stays machine-exact at tiny excess.
    residual = (
        (excess - stress_drop) - pressure * delta_mu * stress_drop / (alpha + stress_drop)
    ) / excess
    # Exact Maxwell tangent relaxation time d(p mu(I(r)))/dr / G.
    relaxation = (pressure * delta_mu * alpha * step) / (alpha + stress_drop) ** 2
    margin = _hadamard_margin(inertial, mu, slope_i)
    valid = (
        jnp.isfinite(returned_t)
        & jnp.isfinite(rate)
        & jnp.isfinite(relaxation)
        & (rate > 0.0)
        & (returned_t <= trial_t + 8.0 * eps * scale)
        & (returned_t >= p_mu_s - 8.0 * eps * scale)
    )
    return (
        returned_t,
        rate,
        relaxation,
        valid,
        residual,
        jnp.asarray(1, dtype=jnp.int32),
        margin,
    )


def _barker_gray_flow_return(
    trial_t: Array,
    pressure: Array,
    physical_pressure: Array,
    parameters: MuIParameters,
    shear: Array,
    step: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Barker & Gray (2017) Eqs. (6.3)-(6.4) return mapping via ``LocalRootPlan``.

    Splits cleanly at the neutral inertial number ``I_N1`` so each sub-branch is
    ``C^infinity`` smooth: the upper branch ``I > I_N1`` is refined from its exact
    quadratic root via ``LocalRootPlan``, while the low branch ``0 < I <= I_N1``
    is solved in ``L = ln(I_N1 / I) >= 0`` so exponentially small creep rates
    never underflow or suffer bisection collapse.
    """
    dtype = pressure.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    zero = jnp.zeros_like(pressure)
    one = jnp.ones_like(pressure)
    root_plan = _BARKER_ROOT_F32 if dtype == jnp.dtype(jnp.float32) else _BARKER_ROOT_F64
    alpha_bg = parameters.barker_alpha
    mu_inf = parameters.barker_mu_infinity
    if alpha_bg is None or mu_inf is None:
        raise ValueError(
            "Barker–Gray regularization requires explicit barker_alpha and barker_mu_infinity."
        )
    alpha_bg = alpha_bg.astype(dtype)
    mu_inf = mu_inf.astype(dtype)

    neutral_eval = _BARKER_GRAY.evaluate(zero, physical_pressure, parameters)
    neutral = neutral_eval.lower_neutral_inertial_number.astype(dtype)
    neutral_valid = neutral_eval.neutral_point_valid

    scale_i_to_r = jnp.sqrt(physical_pressure / parameters.grain_density_kg_m3) / (
        parameters.grain_diameter_m
    )
    # G * dt * r(I) = stiffness_i * I.
    stiffness_i = shear * step * scale_i_to_r
    match_mu = (
        parameters.mu_s * parameters.I_0
        + parameters.mu_2 * neutral
        + mu_inf * neutral * neutral
    ) / (parameters.I_0 + neutral)
    res_at_neutral = trial_t - stiffness_i * neutral - pressure * match_mu

    def solve_upper(
        _: None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        # Upper branch: (stiffness_i + p mu_inf) I^2 + (stiffness_i I_0 + p mu_2 - t_tr) I
        #               - I_0 (t_tr - p mu_s) = 0.
        quad_a = stiffness_i + pressure * mu_inf
        quad_b = stiffness_i * parameters.I_0 + pressure * parameters.mu_2 - trial_t
        quad_c = -parameters.I_0 * (trial_t - pressure * parameters.mu_s)
        disc = jnp.maximum(quad_b * quad_b - 4.0 * quad_a * quad_c, zero)
        sqrt_disc = jnp.sqrt(disc)
        guess_raw = jnp.where(
            quad_b >= 0.0,
            (-2.0 * quad_c) / jnp.maximum(quad_b + sqrt_disc, tiny),
            (-quad_b + sqrt_disc) / jnp.maximum(2.0 * quad_a, tiny),
        )
        guess = jax.lax.stop_gradient(jnp.maximum(guess_raw, neutral))

        def upper_residual(inertial_val: Array) -> Array:
            mu_val = (
                parameters.mu_s * parameters.I_0
                + parameters.mu_2 * inertial_val
                + mu_inf * inertial_val * inertial_val
            ) / (parameters.I_0 + inertial_val)
            return (trial_t - stiffness_i * inertial_val - pressure * mu_val) / trial_t

        inertial, evidence = root_plan.solve_with_diagnostics(upper_residual, guess)
        denom = parameters.I_0 + inertial
        mu_val = (
            parameters.mu_s * parameters.I_0
            + parameters.mu_2 * inertial
            + mu_inf * inertial * inertial
        ) / denom
        slope_i = (
            (parameters.mu_2 - parameters.mu_s) * parameters.I_0
            + mu_inf * inertial * (2.0 * parameters.I_0 + inertial)
        ) / (denom * denom)
        rate = inertial * scale_i_to_r
        returned_t = pressure * mu_val
        relaxation = pressure * slope_i / (shear * scale_i_to_r)
        margin = _hadamard_margin(inertial, mu_val, slope_i)
        valid = (
            neutral_valid
            & evidence.converged
            & jnp.isfinite(returned_t)
            & jnp.isfinite(rate)
            & (inertial > 0.0)
            & (rate > 0.0)
            & (returned_t <= trial_t + 8.0 * eps * trial_t)
        )
        return (
            returned_t,
            rate,
            relaxation,
            valid,
            evidence.residual,
            jnp.asarray(1, dtype=jnp.int32),
            margin,
        )

    def solve_low(
        _: None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        c0 = alpha_bg / (match_mu * match_mu)
        l_lower = jnp.maximum(zero, alpha_bg * (pressure / trial_t) ** 2 - c0)
        max_log = jnp.asarray(
            60.0 if dtype == jnp.dtype(jnp.float32) else 600.0, dtype=dtype
        )

        def solve_creep(
            _: None,
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            log_stress_bound = (
                jnp.log(jnp.maximum(2.0 * stiffness_i * neutral / trial_t, one)) + one
            )
            mu_bound = 4.0 * alpha_bg * (pressure / trial_t) ** 2 - c0 + one
            l_upper = jnp.maximum(l_lower + one, jnp.maximum(log_stress_bound, mu_bound))

            def low_residual(log_ratio: Array) -> Array:
                log_denom = jnp.maximum(log_ratio + c0, tiny)
                mu_low = jnp.sqrt(alpha_bg / log_denom)
                return (
                    trial_t
                    - stiffness_i * neutral * jnp.exp(-log_ratio)
                    - pressure * mu_low
                ) / trial_t

            def bisect(
                _: int | Array, bracket: tuple[Array, Array]
            ) -> tuple[Array, Array]:
                lo, hi = bracket
                mid = 0.5 * (lo + hi)
                negative = low_residual(mid) <= 0.0
                return jnp.where(negative, mid, lo), jnp.where(negative, hi, mid)

            lo, hi = jax.lax.fori_loop(0, 24, bisect, (l_lower, l_upper))
            guess = jax.lax.stop_gradient(0.5 * (lo + hi))
            log_root, evidence = root_plan.solve_with_diagnostics(low_residual, guess)
            log_denom = jnp.maximum(log_root + c0, tiny)
            mu_low = jnp.sqrt(alpha_bg / log_denom)
            inertial = neutral * jnp.exp(-log_root)
            rate = inertial * scale_i_to_r
            returned_t = pressure * mu_low
            ratio_low = 0.5 / log_denom
            relaxation = pressure * mu_low * ratio_low / jnp.maximum(shear * rate, tiny)
            margin = jnp.where(
                mu_low > 0.0,
                _hadamard_margin_from_ratio(ratio_low, mu_low),
                zero,
            )
            valid = (
                neutral_valid
                & evidence.converged
                & jnp.isfinite(returned_t)
                & jnp.isfinite(rate)
                & (inertial > 0.0)
                & (rate > 0.0)
                & (returned_t <= trial_t + 8.0 * eps * trial_t)
            )
            return (
                returned_t,
                rate,
                relaxation,
                valid,
                evidence.residual,
                jnp.asarray(1, dtype=jnp.int32),
                margin,
            )

        return jax.lax.cond(
            l_lower > max_log,
            lambda _: (
                trial_t,
                zero,
                zero,
                neutral_valid,
                zero,
                jnp.asarray(0, dtype=jnp.int32),
                zero,
            ),
            solve_creep,
            None,
        )

    returned_t, rate, relaxation, valid, residual, branch, margin = jax.lax.cond(
        res_at_neutral > 0.0,
        solve_upper,
        solve_low,
        None,
    )
    strict_neutral = res_at_neutral != 0.0
    return returned_t, rate, relaxation, valid, residual, branch, margin, strict_neutral


def _mu_i_principal_for(
    regularization: MuIMPMRegularizationKind,
    eigenvalues: Array,
    data: tuple[tuple[MuIParameters, Array, Array, Array, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    (parameters, shear, bulk, step, jacobian), scalars = data
    dtype = eigenvalues.dtype
    sqrt3 = jnp.sqrt(jnp.asarray(3.0, dtype=dtype))
    _, trial_tau, pressure, q, deviator = principal_trial(eigenvalues, shear, bulk)
    trial_t = q / sqrt3
    trial_energy = q**2 / (6.0 * shear) + pressure**2 / (2.0 * bulk)
    zero = jnp.zeros_like(pressure)
    connected = pressure > 0.0
    physical_pressure = jnp.where(connected, pressure / jacobian, jnp.ones_like(pressure))

    def dense(
        _: None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        match regularization:
            case "jop":
                excess = trial_t - pressure * parameters.mu_s
                returned_t, rate, relaxation, valid, residual, branch, margin = (
                    jax.lax.cond(
                        (excess > 0.0) & (step > 0.0),
                        lambda _: _jop_flow_return(
                            trial_t,
                            pressure,
                            excess,
                            physical_pressure,
                            parameters,
                            shear,
                            step,
                        ),
                        lambda _: (
                            trial_t,
                            zero,
                            zero,
                            jnp.asarray(True),
                            excess,
                            jnp.asarray(0, dtype=jnp.int32),
                            zero,
                        ),
                        None,
                    )
                )
                strict_yield = trial_t != pressure * parameters.mu_s
                return (
                    returned_t,
                    rate,
                    relaxation,
                    valid,
                    residual,
                    branch,
                    margin,
                    strict_yield,
                )
            case "barker-gray-2017":
                return jax.lax.cond(
                    (trial_t > 0.0) & (step > 0.0),
                    lambda _: _barker_gray_flow_return(
                        trial_t,
                        pressure,
                        physical_pressure,
                        parameters,
                        shear,
                        step,
                    ),
                    lambda _: (
                        trial_t,
                        zero,
                        zero,
                        jnp.asarray(True),
                        trial_t - pressure * parameters.mu_s,
                        jnp.asarray(0, dtype=jnp.int32),
                        zero,
                        trial_t != 0.0,
                    ),
                    None,
                )
            case _:
                assert_never(regularization)

    (
        returned_t,
        rate,
        relaxation,
        converged,
        residual,
        branch,
        hadamard_margin,
        strict_yield,
    ) = jax.lax.cond(
        connected,
        dense,
        lambda _: (
            zero,
            zero,
            zero,
            jnp.asarray(True),
            zero,
            jnp.asarray(2, dtype=jnp.int32),
            zero,
            jnp.asarray(True),
        ),
        None,
    )
    denominator = jnp.where(trial_t > 0.0, trial_t, jnp.ones_like(trial_t))
    tau = jnp.where(
        connected,
        jnp.where(
            branch == 0, trial_tau, deviator * (returned_t / denominator) - pressure
        ),
        jnp.zeros_like(trial_tau),
    )
    corrected = elastic_principal_metric(tau, shear, bulk)
    energy = jnp.where(
        connected, returned_t**2 / (2.0 * shear) + pressure**2 / (2.0 * bulk), zero
    )
    dissipation = jnp.where(connected, returned_t * step * rate, trial_energy)
    successful = (
        converged
        & (step >= 0.0)
        & jnp.isfinite(step)
        & (jacobian > 0.0)
        & (~connected | (trial_t <= pressure * parameters.mu_s) | (step > 0.0))
    )
    return jnp.stack((tau, corrected)), {
        "scalars": scalars,
        "successful": successful,
        "branch_code": branch,
        "energy": energy,
        "dissipation": dissipation,
        "yield_residual": residual,
        "plastic_multiplier": step * rate / sqrt3,
        "plastic_shear_rate": rate,
        "relaxation_time": relaxation,
        "hadamard_margin": hadamard_margin,
        "physical_pressure": jnp.where(connected, physical_pressure, zero),
        "inertial_number": jnp.where(
            connected,
            rate
            * parameters.grain_diameter_m
            * jnp.sqrt(
                parameters.grain_density_kg_m3
                / jnp.where(connected, physical_pressure, jnp.ones_like(pressure))
            ),
            zero,
        ),
        "strict_branch": (pressure != 0.0) & (~connected | strict_yield),
    }


def _mu_i_principal_jop(
    eigenvalues: Array,
    data: tuple[tuple[MuIParameters, Array, Array, Array, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    return _mu_i_principal_for("jop", eigenvalues, data)


def _mu_i_principal_barker_gray(
    eigenvalues: Array,
    data: tuple[tuple[MuIParameters, Array, Array, Array, Array], Array],
) -> tuple[Array, dict[str, Array]]:
    return _mu_i_principal_for("barker-gray-2017", eigenvalues, data)


@final
class MuIMPMConstitutivePlan(AbstractImplicitMPMConstitutivePlan, NonTrainableState):
    """Three-dimensional Jop or Barker–Gray (2017) μ(I) material; moduli are dynamic leaves.

    Pass canonical ``MuIParameters`` to evaluate. Branch codes are 0 elastic,
    1 viscoplastic, 2 disconnected, -1 failure. History stores six packed B_e
    components followed by nine row-major previous-F entries, with no scalars.
    """

    shear_modulus: Array
    bulk_modulus: Array
    regularization: MuIMPMRegularizationKind = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        shear_modulus: ArrayLike,
        bulk_modulus: ArrayLike,
        /,
        *,
        regularization: MuIMPMRegularizationKind = "jop",
    ) -> None:
        regularization_ = parse(
            regularization, MuIMPMRegularizationKind, "regularization"
        )
        shear, bulk = jnp.asarray(shear_modulus), jnp.asarray(bulk_modulus)
        if shear.shape != () or bulk.shape != ():
            raise ValueError("μ(I) elastic moduli must be scalar.")
        dtype = jnp.result_type(shear, bulk)
        if not jnp.issubdtype(dtype, jnp.floating):
            dtype = jnp.dtype(jnp.float32)
        shear, bulk = shear.astype(dtype), bulk.astype(dtype)
        shear, bulk = eqx.error_if(
            (shear, bulk),
            ~jnp.isfinite(shear) | ~jnp.isfinite(bulk) | (shear <= 0.0) | (bulk <= 0.0),
            "μ(I) elastic moduli must be positive and finite.",
        )
        self.shear_modulus, self.bulk_modulus = shear, bulk
        self.regularization = regularization_
        self.dimension, self.kinematics, self.state_shape = 3, "three_dimensional", (15,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            supports_implicit=True,
        )
        match regularization_:
            case "jop":
                law_id = _JOP.law_id
                solver_id = "citardauq-quadratic-closed-form"
            case "barker-gray-2017":
                law_id = _BARKER_GRAY.law_id
                solver_id = f"{_BARKER_ROOT_F64.plan_id}:{_BARKER_ROOT_F32.plan_id}"
            case _:
                assert_never(regularization_)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mu-i-mpm",
                "regularization": regularization_,
                "elasticity": "multiplicative-hencky",
                "history": "spatial-elastic-metric-relative-deformation",
                "law_id": law_id,
                "return_solver": solver_id,
                "relative_solve_plan_id": _SOLVE.plan_id,
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        identity = jnp.eye(3, dtype=dtype)
        initial = jnp.concatenate((pack_metric(identity), identity.reshape((9,))))
        return jnp.broadcast_to(initial, batch_shape + self.state_shape)

    def _validate_parameters(self, parameters: MuIParameters) -> None:
        match self.regularization:
            case "jop":
                return
            case "barker-gray-2017":
                if (
                    parameters.barker_alpha is None
                    or parameters.barker_mu_infinity is None
                ):
                    raise ValueError(
                        "Barker–Gray μ(I) requires explicit barker_alpha and barker_mu_infinity in MuIParameters."
                    )
                return
            case _:
                assert_never(self.regularization)

    @checked
    def initialize_state_from_stress(
        self, kirchhoff_stress: ArrayLike, parameters: MuIParameters, /
    ) -> PrestressedMaterialState:
        """Invert Hencky elasticity at F=I without projecting prestress.
        Stress is tension-positive: hydrostatic compression is -p I. At
        F_previous=I the supplied Kirchhoff stress also equals Cauchy stress.

        Admissibility is the static friction cone (or stress-free disconnection);
        a viscoplastic overstress is reported, not silently returned.
        """
        self._validate_parameters(parameters)
        stress = jnp.asarray(kirchhoff_stress)
        if stress.shape[-2:] != (3, 3):
            raise ValueError("Kirchhoff stress must end in 3x3.")
        identity = jnp.broadcast_to(jnp.eye(3, dtype=stress.dtype), stress.shape)
        mean = jnp.trace(stress, axis1=-2, axis2=-1) / 3.0
        deviator = stress - mean[..., None, None] * identity
        strain = deviator / (2.0 * self.shear_modulus) + (
            mean[..., None, None] * identity / (3.0 * self.bulk_modulus)
        )
        metric = hermitian_exp(2.0 * strain)
        state = jnp.concatenate(
            (pack_metric(metric.value), identity.reshape(stress.shape[:-2] + (9,))),
            axis=-1,
        )
        shear = jnp.sqrt(jnp.sum(deviator**2, axis=(-2, -1)) / 2.0)
        pressure = -mean
        value = shear - pressure * parameters.mu_s
        scale = jnp.maximum(
            jnp.maximum(self.shear_modulus, self.bulk_modulus),
            jnp.max(jnp.abs(stress), axis=(-2, -1)),
        )
        symmetric = jnp.all(stress == jnp.swapaxes(stress, -1, -2), axis=(-2, -1))
        admissible = (
            metric.valid
            & symmetric
            & jnp.all(jnp.isfinite(state), axis=-1)
            & (pressure >= 0.0)
            & (value <= 1.0e-10 * scale)
        )
        return PrestressedMaterialState(state, admissible, value)

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: MuIParameters,
        step: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        kinematics = solve_small_linear(_SOLVE, deformation, jnp.zeros_like(deformation))
        previous = history[6:15].reshape((3, 3))
        relative_solve = solve_small_linear(_SOLVE, previous.T, deformation.T)
        relative = relative_solve.value.T
        trial = relative @ unpack_metric(history[:6]) @ relative.T
        context = (
            parameters,
            self.shear_modulus,
            self.bulk_modulus,
            step,
            kinematics.determinant,
        )
        match self.regularization:
            case "jop":
                principal_fn = _mu_i_principal_jop
                function_id = "mu-i-hencky"
            case "barker-gray-2017":
                principal_fn = _mu_i_principal_barker_gray
                function_id = "mu-i-barker-gray-2017-hencky"
            case _:
                assert_never(self.regularization)
        result = evaluate_elastic_metric_point(
            deformation,
            trial,
            history,
            density,
            context,
            principal_fn,
            function_id=function_id,
            step_size=step,
            wave_modulus=self.bulk_modulus + 4.0 * self.shear_modulus / 3.0,
            solve_plan=_SOLVE,
            kinematics=kinematics,
            history_successful=relative_solve.successful
            & (relative_solve.determinant > 0.0),
        )
        diagnostics = result[-1]
        diagnostics["previous_deformation_condition"] = relative_solve.condition_estimate
        diagnostics["relative_deformation_residual"] = relative_solve.residual_norm
        diagnostics["tangent_successful"] = (
            diagnostics["tangent_successful"] & diagnostics["strict_branch"]
        )
        diagnostics["suggested_step"] = jnp.where(
            result[6],
            jnp.where(
                result[5] == 1,
                diagnostics["relaxation_time"],
                jnp.asarray(jnp.inf, dtype=step.dtype),
            ),
            0.5 * step,
        )
        return result

    @checked
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: MuIParameters,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        self._validate_parameters(parameters)
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("μ(I) deformation must end in 3x3.")
        shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), shape
        )
        step = jnp.asarray(step_size, dtype=deformation.dtype)
        if history.shape != shape + self.state_shape or step.shape != ():
            raise ValueError("μ(I) history shape or scalar step size changed.")
        outputs = jax.vmap(
            lambda f, state, rho: self._point(f, state, rho, parameters, step)
        )(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 15)),
            density.reshape((-1,)),
        )
        stress, trial, energy, speed, dissipation, branch, successful, diagnostics = (
            outputs
        )
        return MPMConstitutiveResponse(
            stress.reshape(shape + (3, 3)),
            trial.reshape(shape + self.state_shape),
            energy.reshape(shape),
            speed.reshape(shape),
            dissipation_increment=dissipation.reshape(shape),
            branch_code=branch.reshape(shape),
            suggested_step=diagnostics["suggested_step"].reshape(shape),
            successful=successful.reshape(shape),
            admissible=successful.reshape(shape),
            diagnostics={
                key: value.reshape(shape + value.shape[1:])
                for key, value in diagnostics.items()
            },
        )

    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: MuIParameters,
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
        step = jnp.asarray(step_size, dtype=deformation.dtype)

        def stress(f: Array, state: Array, rho: Array) -> Array:
            return self._point(f, state, rho, parameters, step)[0]

        tangent = jax.vmap(jax.jacfwd(stress))(
            deformation.reshape((-1, 3, 3)),
            history.reshape((-1, 15)),
            density.reshape((-1,)),
        ).reshape(shape + (3, 3, 3, 3))
        successful = response.diagnostics["tangent_successful"] & jnp.all(
            jnp.isfinite(tangent), axis=(-4, -3, -2, -1)
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


__all__ = [
    "MuIMPMConstitutivePlan",
    "MuIMPMRegularizationKind",
]
