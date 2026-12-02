#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""ITU-R P.2040 RF materials, ITU-R P.833 canopy attenuation, thin-slab Fresnel, and roughness.

All frequency-domain electromagnetic quantities follow the ``exp(-i omega t)``
convention shared across ``phydrax.optics`` and ``phydrax.solver``: passive media
have complex relative permittivity ``eps_r = eps_r' + i * sigma / (omega * eps_0)``
with ``Im(eps_r) >= 0`` and complex refractive index ``n = sqrt(eps_r)`` on the
passive branch ``Im(n) >= 0``.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._physical import ElectromagneticScaleContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState, ParameterOwner
from ..._validation import finite_real_scalar
from ...special import ive
from ...typing import checked, Complex128, Float64, parse, Scalar, VariadicDim


type ITUMaterialName = Literal[
    "concrete",
    "brick",
    "plasterboard",
    "wood",
    "glass",
    "ceiling_board",
    "chipboard",
    "plywood",
    "marble",
    "floorboard",
    "metal",
    "very_dry_ground",
    "medium_dry_ground",
    "wet_ground",
    "vehicle_metal",
    "concrete_floor",
]

type ScatteringPatternKind = Literal[
    "lambertian",
    "directive",
    "backscattering",
    "dual-lobe",
]

type RoughnessModelKind = Literal[
    "none",
    "ament",
    "miller-brown",
]

_SI_EM = ElectromagneticScaleContract.si()
SPEED_OF_LIGHT_M_S: float = float(_SI_EM.speed_of_light)
VACUUM_PERMITTIVITY_F_M: float = float(_SI_EM.vacuum_permittivity)
VACUUM_PERMEABILITY_H_M: float = float(_SI_EM.vacuum_permeability)
VACUUM_IMPEDANCE_OHM: float = math.sqrt(VACUUM_PERMEABILITY_H_M / VACUUM_PERMITTIVITY_F_M)

# Fixed 16x16 Gauss-Legendre x periodic trapezoidal rule for Degli-Esposti normalization.
_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)
_HEMI_MU_NODES = 0.5 * (_GL_NODES_16 + 1.0)
_HEMI_MU_WEIGHTS = 0.5 * _GL_WEIGHTS_16
_HEMI_PHI_NODES = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
_HEMI_PHI_WEIGHT = 2.0 * math.pi / 16.0


class _SlabBatchDims(VariadicDim):
    """Broadcast batch dimensions of a Fresnel slab evaluation."""


def _scalar_f64(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value, dtype=jnp.float64)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    return arr


def _validate_concrete_scalar(
    value: ArrayLike,
    name: str,
    /,
    *,
    lower: float | None = None,
    upper: float | None = None,
    strict_lower: bool = False,
) -> Array:
    arr = _scalar_f64(value, name)
    if isinstance(value, (int, float, np.number)) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        num = finite_real_scalar(float(value), name)
        if lower is not None:
            if strict_lower and num <= lower:
                raise ValueError(f"{name} must be greater than {lower}; got {num}.")
            if not strict_lower and num < lower:
                raise ValueError(f"{name} must be at least {lower}; got {num}.")
        if upper is not None and num > upper:
            raise ValueError(f"{name} must be at most {upper}; got {num}.")
    return arr


def _passive_sqrt(z: Array, /) -> Array:
    """Complex square root choosing the passive ``exp(-i omega t)`` branch ``Im >= 0``."""
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    root = jnp.sqrt(z_c)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    flip = (jnp.imag(root) < zero) | ((jnp.imag(root) == zero) & (jnp.real(root) < zero))
    return jnp.where(flip, -root, root)


@final
class RFMaterialSpec(StrictModule, ParameterOwner):
    """Differentiable ITU-R P.2040 dispersive RF material and roughness specification.

    Constitutive dispersion follows Recommendation ITU-R P.2040-4::

        eps_r'(f) = permittivity_a * (f_GHz ** permittivity_b)
        sigma(f)  = conductivity_c * (f_GHz ** conductivity_d)
        eps_r(f)  = eps_r'(f) + i * sigma(f) / (2 * pi * f_Hz * eps_0)
    """

    __strict_contract__ = True

    permittivity_a: Float64[Scalar]
    permittivity_b: Float64[Scalar]
    conductivity_c: Float64[Scalar]
    conductivity_d: Float64[Scalar]
    thickness_m: Float64[Scalar]
    scattering_coefficient: Float64[Scalar]
    xpd_coefficient: Float64[Scalar]
    roughness_rms_m: Float64[Scalar]
    alpha_r: Float64[Scalar]
    alpha_i: Float64[Scalar]
    lambda_r: Float64[Scalar]
    scattering_pattern: ScatteringPatternKind = eqx.field(static=True)
    roughness_model: RoughnessModelKind = eqx.field(static=True)
    is_pec: bool = eqx.field(static=True)
    name: str = eqx.field(static=True)
    provenance: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        permittivity_a: ArrayLike = 1.0,
        permittivity_b: ArrayLike = 0.0,
        conductivity_c: ArrayLike = 0.0,
        conductivity_d: ArrayLike = 0.0,
        thickness_m: ArrayLike = 0.2,
        scattering_coefficient: ArrayLike = 0.0,
        xpd_coefficient: ArrayLike = 0.0,
        roughness_rms_m: ArrayLike = 0.0,
        alpha_r: ArrayLike = 4.0,
        alpha_i: ArrayLike = 4.0,
        lambda_r: ArrayLike = 0.5,
        scattering_pattern: ScatteringPatternKind = "lambertian",
        roughness_model: RoughnessModelKind = "miller-brown",
        is_pec: bool = False,
        name: str = "custom",
        provenance: str = "user-specified",
    ) -> None:
        if not isinstance(is_pec, bool):
            raise TypeError("is_pec must be a bool.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("provenance must be a non-empty string.")
        pattern_ = parse(scattering_pattern, ScatteringPatternKind, "scattering_pattern")
        rough_ = parse(roughness_model, RoughnessModelKind, "roughness_model")
        self.permittivity_a = _validate_concrete_scalar(
            permittivity_a, "permittivity_a", lower=0.0, strict_lower=True
        )
        self.permittivity_b = _validate_concrete_scalar(permittivity_b, "permittivity_b")
        self.conductivity_c = _validate_concrete_scalar(
            conductivity_c, "conductivity_c", lower=0.0
        )
        self.conductivity_d = _validate_concrete_scalar(conductivity_d, "conductivity_d")
        self.thickness_m = _validate_concrete_scalar(
            thickness_m, "thickness_m", lower=0.0
        )
        self.scattering_coefficient = _validate_concrete_scalar(
            scattering_coefficient, "scattering_coefficient", lower=0.0, upper=1.0
        )
        self.xpd_coefficient = _validate_concrete_scalar(
            xpd_coefficient, "xpd_coefficient", lower=0.0, upper=1.0
        )
        self.roughness_rms_m = _validate_concrete_scalar(
            roughness_rms_m, "roughness_rms_m", lower=0.0
        )
        self.alpha_r = _validate_concrete_scalar(
            alpha_r, "alpha_r", lower=0.0, strict_lower=True
        )
        self.alpha_i = _validate_concrete_scalar(
            alpha_i, "alpha_i", lower=0.0, strict_lower=True
        )
        self.lambda_r = _validate_concrete_scalar(
            lambda_r, "lambda_r", lower=0.0, upper=1.0
        )
        self.scattering_pattern = pattern_
        self.roughness_model = rough_
        self.is_pec = is_pec
        self.name = name.strip()
        self.provenance = provenance.strip()

    def relative_permittivity(self, frequency_hz: ArrayLike, /) -> Array:
        """Evaluate complex relative permittivity ``eps_r(f)`` in ``exp(-i omega t)``."""
        freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
        f_ghz = freq * jnp.asarray(1.0e-9, dtype=jnp.float64)
        eps_real = self.permittivity_a * (f_ghz**self.permittivity_b)
        sigma = self.conductivity_c * (f_ghz**self.conductivity_d)
        omega = jnp.asarray(2.0 * math.pi, dtype=jnp.float64) * freq
        eps_imag = sigma / (
            omega * jnp.asarray(VACUUM_PERMITTIVITY_F_M, dtype=jnp.float64)
        )
        return jax.lax.complex(eps_real, eps_imag)

    def complex_refractive_index(self, frequency_hz: ArrayLike, /) -> Array:
        """Evaluate passive complex refractive index ``n(f) = sqrt(eps_r(f))``."""
        return _passive_sqrt(self.relative_permittivity(frequency_hz))


_ITU_PRESET_TABLE: dict[
    ITUMaterialName, tuple[float, float, float, float, float, float, float]
] = {
    "concrete": (5.24, 0.0, 0.0462, 0.7822, 0.20, 0.0, 0.0),
    "brick": (3.91, 0.0, 0.0238, 0.16, 0.15, 0.0, 0.0),
    "plasterboard": (2.73, 0.0, 0.0085, 0.9395, 0.025, 0.0, 0.0),
    "wood": (1.99, 0.0, 0.0047, 1.0718, 0.04, 0.0, 0.0),
    "glass": (6.31, 0.0, 0.0036, 1.3394, 0.01, 0.0, 0.0),
    "ceiling_board": (1.48, 0.0, 0.0011, 1.0750, 0.02, 0.0, 0.0),
    "chipboard": (2.58, 0.0, 0.0217, 0.7800, 0.02, 0.0, 0.0),
    "plywood": (2.71, 0.0, 0.33, 0.0, 0.02, 0.0, 0.0),
    "marble": (7.074, 0.0, 0.0055, 0.9262, 0.05, 0.0, 0.0),
    "floorboard": (3.66, 0.0, 0.0044, 1.3515, 0.03, 0.0, 0.0),
    "metal": (1.0, 0.0, 1.0e7, 0.0, 0.01, 0.0, 0.0),
    "very_dry_ground": (3.0, 0.0, 0.00015, 2.52, 1.0, 0.0, 0.0),
    "medium_dry_ground": (15.0, -0.1, 0.035, 1.63, 1.0, 0.0, 0.0),
    "wet_ground": (30.0, -0.4, 0.15, 1.30, 1.0, 0.0, 0.0),
    "vehicle_metal": (1.0, 0.0, 1.0e7, 0.0, 0.002, 0.1, 0.001),
    "concrete_floor": (5.24, 0.0, 0.0462, 0.7822, 0.30, 0.0, 0.002),
}


def _itu_p2040_preset_values(
    name: ITUMaterialName, /
) -> tuple[float, float, float, float, float, float, float]:
    """Return ``(a, b, c, d, default_thickness_m, default_S, default_rough_m)``."""
    return _ITU_PRESET_TABLE[name]


def builtin_itu_rf_material(
    name: ITUMaterialName,
    /,
    *,
    thickness_m: ArrayLike | None = None,
    scattering_coefficient: ArrayLike | None = None,
    xpd_coefficient: ArrayLike = 0.0,
    roughness_rms_m: ArrayLike | None = None,
    scattering_pattern: ScatteringPatternKind = "lambertian",
    roughness_model: RoughnessModelKind = "miller-brown",
    alpha_r: ArrayLike = 4.0,
    alpha_i: ArrayLike = 4.0,
    lambda_r: ArrayLike = 0.5,
    is_pec: bool = False,
) -> RFMaterialSpec:
    """Construct one of the 16 canonical ITU-R P.2040-4 RF material presets."""
    name_ = parse(name, ITUMaterialName, "name")
    a, b, c, d, def_thick, def_s, def_rough = _itu_p2040_preset_values(name_)
    return RFMaterialSpec(
        permittivity_a=a,
        permittivity_b=b,
        conductivity_c=c,
        conductivity_d=d,
        thickness_m=def_thick if thickness_m is None else thickness_m,
        scattering_coefficient=(
            def_s if scattering_coefficient is None else scattering_coefficient
        ),
        xpd_coefficient=xpd_coefficient,
        roughness_rms_m=def_rough if roughness_rms_m is None else roughness_rms_m,
        alpha_r=alpha_r,
        alpha_i=alpha_i,
        lambda_r=lambda_r,
        scattering_pattern=scattering_pattern,
        roughness_model=roughness_model,
        is_pec=is_pec,
        name=name_,
        provenance="ITU-R P.2040-4 Table 3",
    )


@final
class CanopyVegetationMaterial(StrictModule, ParameterOwner):
    """Differentiable ITU-R P.833-10 canopy excess attenuation and depolarization model.

    Excess attenuation through in-canopy depth ``d >= 0`` (m) at frequency ``f_GHz``
    and elevation angle ``theta_deg`` follows::

        L_dB(d, f, theta) = A * (f_GHz ** B) * (d ** C) * ((theta_deg + E) ** G)
    """

    __strict_contract__ = True

    param_a: Float64[Scalar]
    param_b: Float64[Scalar]
    param_c: Float64[Scalar]
    param_e: Float64[Scalar]
    param_g: Float64[Scalar]
    scattering_coefficient: Float64[Scalar]
    xpd_coefficient: Float64[Scalar]
    phase_delay_rad_per_m: Float64[Scalar]
    name: str = eqx.field(static=True)
    provenance: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        param_a: ArrayLike = 1.33,
        param_b: ArrayLike = 0.284,
        param_c: ArrayLike = 0.588,
        param_e: ArrayLike = 1.0,
        param_g: ArrayLike = 0.0,
        scattering_coefficient: ArrayLike = 0.15,
        xpd_coefficient: ArrayLike = 0.1,
        phase_delay_rad_per_m: ArrayLike = 0.0,
        name: str = "canopy-vegetation",
        provenance: str = "ITU-R P.833-10",
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("provenance must be a non-empty string.")
        self.param_a = _validate_concrete_scalar(param_a, "param_a", lower=0.0)
        self.param_b = _validate_concrete_scalar(param_b, "param_b")
        self.param_c = _validate_concrete_scalar(
            param_c, "param_c", lower=0.0, strict_lower=True
        )
        self.param_e = _validate_concrete_scalar(
            param_e, "param_e", lower=0.0, strict_lower=True
        )
        self.param_g = _validate_concrete_scalar(param_g, "param_g")
        self.scattering_coefficient = _validate_concrete_scalar(
            scattering_coefficient, "scattering_coefficient", lower=0.0, upper=1.0
        )
        self.xpd_coefficient = _validate_concrete_scalar(
            xpd_coefficient, "xpd_coefficient", lower=0.0, upper=1.0
        )
        self.phase_delay_rad_per_m = _validate_concrete_scalar(
            phase_delay_rad_per_m, "phase_delay_rad_per_m"
        )
        self.name = name.strip()
        self.provenance = provenance.strip()

    def excess_attenuation_db(
        self,
        depth_m: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        elevation_deg: ArrayLike = 0.0,
    ) -> Array:
        """Compute excess vegetation attenuation in dB for in-canopy path depth."""
        depth = jnp.asarray(depth_m, dtype=jnp.float64)
        freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
        elev = jnp.asarray(elevation_deg, dtype=jnp.float64)
        f_ghz = freq * jnp.asarray(1.0e-9, dtype=jnp.float64)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        pos = depth > zero
        safe_depth = jnp.where(pos, depth, one)
        depth_term = jnp.where(pos, safe_depth**self.param_c, zero)
        angle_base = jnp.maximum(jnp.abs(elev) + self.param_e, jnp.asarray(1.0e-12))
        return (
            self.param_a * (f_ghz**self.param_b) * depth_term * (angle_base**self.param_g)
        )

    def transmission_jones(
        self,
        depth_m: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        elevation_deg: ArrayLike = 0.0,
    ) -> Array:
        """Return 2x2 polarimetric canopy transmission Jones matrix in ``exp(-i omega t)``."""
        depth = jnp.asarray(depth_m, dtype=jnp.float64)
        loss_db = self.excess_attenuation_db(
            depth, frequency_hz, elevation_deg=elevation_deg
        )
        amp = jnp.power(
            jnp.asarray(10.0, dtype=jnp.float64),
            -loss_db / jnp.asarray(20.0, dtype=jnp.float64),
        )
        phase = self.phase_delay_rad_per_m * jnp.maximum(
            depth, jnp.asarray(0.0, dtype=jnp.float64)
        )
        phasor = jax.lax.complex(jnp.cos(phase), jnp.sin(phase))
        kx = jnp.clip(
            self.xpd_coefficient,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        co = jnp.sqrt(jnp.maximum(jnp.asarray(1.0, dtype=jnp.float64) - kx, 1.0e-30))
        co = jnp.where(kx < jnp.asarray(1.0, dtype=jnp.float64), co, 0.0).astype(
            jnp.complex128
        )
        cr = jnp.sqrt(jnp.maximum(kx, 1.0e-30))
        cr = jnp.where(kx > jnp.asarray(0.0, dtype=jnp.float64), cr, 0.0).astype(
            jnp.complex128
        )
        scale = amp.astype(jnp.complex128) * phasor
        row0 = jnp.stack((co * scale, cr * scale), axis=-1)
        row1 = jnp.stack((cr * scale, co * scale), axis=-1)
        return jnp.stack((row0, row1), axis=-2)


@final
class FresnelSlabCoefficients(StrictModule, NonTrainableState):
    """Complex thin-slab Fresnel amplitudes and roughness/scattering attenuation factors."""

    __strict_contract__ = True

    r_s: Complex128[_SlabBatchDims]
    r_p: Complex128[_SlabBatchDims]
    t_s: Complex128[_SlabBatchDims]
    t_p: Complex128[_SlabBatchDims]
    roughness_factor: Float64[_SlabBatchDims]
    specular_scale: Float64[_SlabBatchDims]


def roughness_attenuation_factor(
    roughness_rms_m: ArrayLike,
    frequency_hz: ArrayLike,
    cos_theta_i: ArrayLike,
    /,
    *,
    model: RoughnessModelKind = "miller-brown",
) -> Array:
    """Evaluate coherent specular roughness factor (Ament or Miller-Brown)."""
    model_ = parse(model, RoughnessModelKind, "model")
    sigma_h = jnp.asarray(roughness_rms_m, dtype=jnp.float64)
    freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
    cos_t = jnp.clip(
        jnp.asarray(cos_theta_i, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    k0 = jnp.asarray(2.0 * math.pi / SPEED_OF_LIGHT_M_S, dtype=jnp.float64) * freq
    g_arg = jnp.asarray(2.0, dtype=jnp.float64) * ((k0 * sigma_h * cos_t) ** 2)
    match model_:
        case "none":
            return jnp.ones_like(g_arg, dtype=jnp.float64)
        case "ament":
            return jnp.exp(-g_arg)
        case "miller-brown":
            return jnp.asarray(ive(0, g_arg), dtype=jnp.float64)
        case _ as unreachable:
            assert_never(unreachable)


def _single_interface_fresnel(
    n_a: Array,
    n_b: Array,
    cos_a: Array,
    cos_b: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Single-interface Fresnel ``(r_s, r_p, t_s, t_p)`` in Phydrax optics convention."""
    one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    two_c = jnp.asarray(2.0 + 0.0j, dtype=jnp.complex128)
    zero_c = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
    den_s = n_a * cos_a + n_b * cos_b
    den_p = n_b * cos_a + n_a * cos_b
    safe_s = jnp.where(den_s != zero_c, den_s, one_c)
    safe_p = jnp.where(den_p != zero_c, den_p, one_c)
    r_s = (n_a * cos_a - n_b * cos_b) / safe_s
    r_p = (n_b * cos_a - n_a * cos_b) / safe_p
    t_s = two_c * n_a * cos_a / safe_s
    t_p = two_c * n_a * cos_a / safe_p
    return r_s, r_p, t_s, t_p


def _airy_thin_slab(
    n0: Array,
    n1: Array,
    n2: Array,
    cos_theta_0: Array,
    frequency_hz: Array,
    thickness_m: Array,
    single_interface: bool,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Exact coherent multi-reflection Airy slab ``(R_s, R_p, T_s, T_p)`` in ``exp(-i omega t)``."""
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    sin2 = one_f - cos_theta_0 * cos_theta_0
    tangential_sq = (n0 * n0) * sin2.astype(jnp.complex128)
    kz1 = _passive_sqrt(n1 * n1 - tangential_sq)
    kz2 = _passive_sqrt(n2 * n2 - tangential_sq)
    cos0 = cos_theta_0.astype(jnp.complex128)
    cos1 = kz1 / n1
    cos2 = kz2 / n2
    r01_s, r01_p, t01_s, t01_p = _single_interface_fresnel(n0, n1, cos0, cos1)
    if single_interface:
        return r01_s, r01_p, t01_s, t01_p
    r12_s, r12_p, t12_s, t12_p = _single_interface_fresnel(n1, n2, cos1, cos2)
    k0 = jnp.asarray(2.0 * math.pi / SPEED_OF_LIGHT_M_S, dtype=jnp.float64) * frequency_hz
    beta = k0.astype(jnp.complex128) * kz1 * thickness_m.astype(jnp.complex128)
    single_pass = jnp.exp(jnp.asarray(1.0j, dtype=jnp.complex128) * beta)
    round_trip = single_pass * single_pass
    den_s = one_c + r01_s * r12_s * round_trip
    den_p = one_c + r01_p * r12_p * round_trip
    r_s = (r01_s + r12_s * round_trip) / den_s
    r_p = (r01_p + r12_p * round_trip) / den_p
    t_s = (t01_s * t12_s * single_pass) / den_s
    t_p = (t01_p * t12_p * single_pass) / den_p
    return r_s, r_p, t_s, t_p


@checked
def evaluate_fresnel_slab(
    material: RFMaterialSpec,
    frequency_hz: ArrayLike,
    cos_theta_i: ArrayLike,
    /,
    *,
    ambient_index: ArrayLike = 1.0,
    substrate_index: ArrayLike | None = None,
    single_interface: bool = False,
    apply_roughness: bool = True,
    apply_scattering_reduction: bool = True,
) -> FresnelSlabCoefficients:
    """Evaluate coherent thin-slab Fresnel amplitudes with roughness and diffuse scaling.

    In the lossless slab limit, ``(r_s, r_p, t_s, t_p)`` match
    :class:`phydrax.optics.wave.ThinFilmInterferencePlan` to machine precision.
    """
    if not isinstance(single_interface, bool):
        raise TypeError("single_interface must be a bool.")
    if not isinstance(apply_roughness, bool):
        raise TypeError("apply_roughness must be a bool.")
    if not isinstance(apply_scattering_reduction, bool):
        raise TypeError("apply_scattering_reduction must be a bool.")
    freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
    cos_i = jnp.clip(
        jnp.asarray(cos_theta_i, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    n0 = jnp.asarray(ambient_index, dtype=jnp.complex128)
    n2 = (
        n0
        if substrate_index is None
        else jnp.asarray(substrate_index, dtype=jnp.complex128)
    )
    batch_shape = jnp.broadcast_shapes(freq.shape, cos_i.shape, n0.shape, n2.shape)
    freq_b = jnp.broadcast_to(freq, batch_shape)
    cos_b = jnp.broadcast_to(cos_i, batch_shape)
    n0_b = jnp.broadcast_to(n0, batch_shape)
    n2_b = jnp.broadcast_to(n2, batch_shape)

    if material.is_pec:
        r_s = jnp.full(batch_shape, -1.0 + 0.0j, dtype=jnp.complex128)
        r_p = jnp.full(batch_shape, 1.0 + 0.0j, dtype=jnp.complex128)
        t_s = jnp.zeros(batch_shape, dtype=jnp.complex128)
        t_p = jnp.zeros(batch_shape, dtype=jnp.complex128)
    else:
        n1_b = jnp.broadcast_to(material.complex_refractive_index(freq_b), batch_shape)
        r_s, r_p, t_s, t_p = _airy_thin_slab(
            n0_b,
            n1_b,
            n2_b,
            cos_b,
            freq_b,
            material.thickness_m,
            single_interface,
        )

    rough = (
        roughness_attenuation_factor(
            material.roughness_rms_m, freq_b, cos_b, model=material.roughness_model
        )
        if apply_roughness
        else jnp.ones(batch_shape, dtype=jnp.float64)
    )
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    s_coeff = jnp.clip(material.scattering_coefficient, jnp.asarray(0.0), one_f)
    s_sq = s_coeff * s_coeff
    red_val = jnp.where(
        s_sq < one_f,
        jnp.sqrt(jnp.maximum(one_f - s_sq, jnp.asarray(1.0e-30, dtype=jnp.float64))),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    spec_scale = (
        jnp.broadcast_to(red_val, batch_shape)
        if apply_scattering_reduction
        else jnp.ones(batch_shape, dtype=jnp.float64)
    )
    total_spec = (rough * spec_scale).astype(jnp.complex128)
    return FresnelSlabCoefficients(
        r_s=r_s * total_spec,
        r_p=r_p * total_spec,
        t_s=t_s,
        t_p=t_p,
        roughness_factor=rough,
        specular_scale=spec_scale,
    )


def _directive_lobe_norm(cos_theta_lobe: Array, alpha: Array, /) -> Array:
    """Hemispherical normalization integral for Degli-Esposti directive lobe."""
    batch_shape = cos_theta_lobe.shape
    mu = jnp.asarray(_HEMI_MU_NODES, dtype=jnp.float64)
    w_mu = jnp.asarray(_HEMI_MU_WEIGHTS, dtype=jnp.float64)
    cos_phi = jnp.cos(jnp.asarray(_HEMI_PHI_NODES, dtype=jnp.float64))
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    sin_lobe = jnp.sqrt(jnp.maximum(one - cos_theta_lobe * cos_theta_lobe, zero))
    sin_s = jnp.sqrt(jnp.maximum(one - mu * mu, zero))
    cos_flat = jnp.reshape(cos_theta_lobe, (-1, 1, 1))
    sin_flat = jnp.reshape(sin_lobe, (-1, 1, 1))
    cos_psi = (
        cos_flat * mu[None, None, :]
        + sin_flat * sin_s[None, None, :] * cos_phi[None, :, None]
    )
    kernel = jnp.power(
        jnp.clip(
            jnp.asarray(0.5, dtype=jnp.float64) * (one + cos_psi),
            jnp.asarray(1.0e-30, dtype=jnp.float64),
            one,
        ),
        alpha,
    )
    integral_mu = jnp.sum(kernel * w_mu[None, None, :], axis=-1)
    result = jnp.sum(integral_mu, axis=-1) * jnp.asarray(
        _HEMI_PHI_WEIGHT, dtype=jnp.float64
    )
    return jnp.reshape(result, batch_shape)


def _normalize_vecs(vectors: Array, /) -> Array:
    norm = jnp.sqrt(
        jnp.maximum(
            jnp.sum(vectors * vectors, axis=-1, keepdims=True),
            jnp.asarray(1.0e-30, dtype=jnp.float64),
        )
    )
    return vectors / norm


@checked
def evaluate_scattering_pattern(
    material: RFMaterialSpec,
    k_in: ArrayLike,
    k_out: ArrayLike,
    normal: ArrayLike,
    /,
) -> Array:
    """Evaluate normalized Degli-Esposti diffuse scattering pattern ``f_s`` (1/sr).

    ``k_in`` points toward the surface (``k_in . n < 0``), ``k_out`` points away
    from the surface into the upper hemisphere (``k_out . n > 0``).
    """
    ki = _normalize_vecs(jnp.asarray(k_in, dtype=jnp.float64))
    ko = _normalize_vecs(jnp.asarray(k_out, dtype=jnp.float64))
    n = _normalize_vecs(jnp.asarray(normal, dtype=jnp.float64))
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    half = jnp.asarray(0.5, dtype=jnp.float64)

    cos_in = jnp.clip(-jnp.sum(ki * n, axis=-1), zero, one)
    cos_out = jnp.clip(jnp.sum(ko * n, axis=-1), zero, one)
    k_ref = (
        ki
        - jnp.asarray(2.0, dtype=jnp.float64)
        * jnp.sum(ki * n, axis=-1, keepdims=True)
        * n
    )
    cos_psi_r = jnp.clip(jnp.sum(k_ref * ko, axis=-1), -one, one)
    cos_psi_i = jnp.clip(jnp.sum((-ki) * ko, axis=-1), -one, one)

    match material.scattering_pattern:
        case "lambertian":
            pattern = cos_out / jnp.asarray(math.pi, dtype=jnp.float64)
        case "directive":
            norm_r = _directive_lobe_norm(cos_in, material.alpha_r)
            lobe_r = jnp.power(
                jnp.clip(half * (one + cos_psi_r), 1.0e-30, one), material.alpha_r
            )
            pattern = lobe_r / jnp.maximum(
                norm_r, jnp.asarray(1.0e-30, dtype=jnp.float64)
            )
        case "backscattering":
            norm_i = _directive_lobe_norm(cos_in, material.alpha_i)
            lobe_i = jnp.power(
                jnp.clip(half * (one + cos_psi_i), 1.0e-30, one), material.alpha_i
            )
            pattern = lobe_i / jnp.maximum(
                norm_i, jnp.asarray(1.0e-30, dtype=jnp.float64)
            )
        case "dual-lobe":
            norm_r = _directive_lobe_norm(cos_in, material.alpha_r)
            norm_i = _directive_lobe_norm(cos_in, material.alpha_i)
            lobe_r = jnp.power(
                jnp.clip(half * (one + cos_psi_r), 1.0e-30, one), material.alpha_r
            )
            lobe_i = jnp.power(
                jnp.clip(half * (one + cos_psi_i), 1.0e-30, one), material.alpha_i
            )
            p_r = lobe_r / jnp.maximum(norm_r, jnp.asarray(1.0e-30, dtype=jnp.float64))
            p_i = lobe_i / jnp.maximum(norm_i, jnp.asarray(1.0e-30, dtype=jnp.float64))
            pattern = material.lambda_r * p_r + (one - material.lambda_r) * p_i
        case _ as unreachable:
            assert_never(unreachable)
    return jnp.where((cos_in > zero) & (cos_out > zero), pattern, zero)


@checked
def evaluate_diffuse_jones_matrix(
    material: RFMaterialSpec,
    frequency_hz: ArrayLike,
    k_in: ArrayLike,
    k_out: ArrayLike,
    normal: ArrayLike,
    patch_area_m2: ArrayLike,
    /,
    *,
    phase_offsets_rad: ArrayLike | None = None,
) -> Array:
    """Evaluate Degli-Esposti effective-roughness 2x2 polarimetric Jones scattering matrix."""
    ki = _normalize_vecs(jnp.asarray(k_in, dtype=jnp.float64))
    ko = _normalize_vecs(jnp.asarray(k_out, dtype=jnp.float64))
    n = _normalize_vecs(jnp.asarray(normal, dtype=jnp.float64))
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)
    area = jnp.maximum(jnp.asarray(patch_area_m2, dtype=jnp.float64), zero)
    cos_in = jnp.clip(-jnp.sum(ki * n, axis=-1), zero, one)
    fresnel = evaluate_fresnel_slab(
        material,
        frequency_hz,
        cos_in,
        apply_roughness=False,
        apply_scattering_reduction=False,
    )
    pattern = evaluate_scattering_pattern(material, ki, ko, n)
    rad = pattern * cos_in * area
    amp = material.scattering_coefficient * jnp.where(
        rad > zero,
        jnp.sqrt(jnp.maximum(rad, tiny)),
        zero,
    )
    kx = jnp.clip(material.xpd_coefficient, zero, one)
    co = jnp.where(kx < one, jnp.sqrt(jnp.maximum(one - kx, tiny)), zero).astype(
        jnp.complex128
    )
    cr = jnp.where(kx > zero, jnp.sqrt(jnp.maximum(kx, tiny)), zero).astype(
        jnp.complex128
    )
    if phase_offsets_rad is None:
        phasors = jnp.ones((*amp.shape, 2, 2), dtype=jnp.complex128)
    else:
        phi = jnp.asarray(phase_offsets_rad, dtype=jnp.float64)
        if phi.shape[-2:] != (2, 2):
            raise ValueError("phase_offsets_rad must have trailing shape (2, 2).")
        phasors = jax.lax.complex(jnp.cos(phi), jnp.sin(phi))
    amp_c = amp.astype(jnp.complex128)
    j00 = amp_c * co * fresnel.r_s * phasors[..., 0, 0]
    j01 = amp_c * cr * fresnel.r_p * phasors[..., 0, 1]
    j10 = amp_c * cr * fresnel.r_s * phasors[..., 1, 0]
    j11 = amp_c * co * fresnel.r_p * phasors[..., 1, 1]
    return jnp.stack(
        (jnp.stack((j00, j01), axis=-1), jnp.stack((j10, j11), axis=-1)),
        axis=-2,
    )


__all__ = [
    "CanopyVegetationMaterial",
    "FresnelSlabCoefficients",
    "ITUMaterialName",
    "RFMaterialSpec",
    "RoughnessModelKind",
    "SPEED_OF_LIGHT_M_S",
    "ScatteringPatternKind",
    "VACUUM_IMPEDANCE_OHM",
    "VACUUM_PERMEABILITY_H_M",
    "VACUUM_PERMITTIVITY_F_M",
    "builtin_itu_rf_material",
    "evaluate_diffuse_jones_matrix",
    "evaluate_fresnel_slab",
    "evaluate_scattering_pattern",
    "roughness_attenuation_factor",
]
