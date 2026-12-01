#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Analytic-simplex narrowphase contact against quantized two-level SDF subgrids."""

from __future__ import annotations

import math
from enum import IntFlag
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    reason_bits_where,
    safe_norm,
    switch_where,
    SwitchDeclaration,
)
from phydrax._fingerprint import canonical_fingerprint
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax._validation import canonical_identifier
from phydrax.discretization.particle._rigid_body import (
    _normalize_quaternion,
    quaternion_rotation_matrix,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    PreparedQuantizedSubgridSDF,
    QuantizedSDFQueryResult,
    sample_quantized_subgrid_sdf,
)
from phydrax.ein import contract
from phydrax.typing import (
    AnyDim,
    Bool,
    checked,
    ConvertibleToArray,
    Float,
    Scalar,
    VariadicDim,
)

from ._guarantee import ContactGuaranteeLevel
from ._implicit_geometry import AbstractImplicitContactGeometry
from ._surface import CollisionFeatureKind, CollisionFeaturePolicy


class ContactBatchDims(VariadicDim):
    """Arbitrary leading batch dimensions for SDF narrowphase witness batches."""


class SDFNarrowphaseReason(IntFlag):
    """Domain admissibility reason bits for SDF narrowphase contact witnesses."""

    NONE = 0
    MEDIAL_AXIS_FALLBACK = 1 << (DOMAIN_REASON_SHIFT + 0)
    CULLED = 1 << (DOMAIN_REASON_SHIFT + 1)
    CLUSTER_OVERFLOW = 1 << (DOMAIN_REASON_SHIFT + 2)


SDF_MEDIAL_AXIS_SWITCH = SwitchDeclaration(
    "discretization.contact.sdf_medial_axis_fallback",
    "SDF gradient norm minus policy.gradient_floor",
    smoothness="jump",
    route_note="substitutes deterministic unit normal when query hits medial axis",
)
SDF_GOLDEN_SECTION_SWITCH = SwitchDeclaration(
    "discretization.contact.sdf_golden_section_branch",
    "left minus right interior segment SDF samples",
    smoothness="kink",
    route_note="selects shrinking bracket half in fixed-iteration Golden Section search",
)
SDF_SPHERICAL_CULL_SWITCH = SwitchDeclaration(
    "discretization.contact.sdf_spherical_cull",
    "centroid SDF minus circumscribed sphere radius plus cull threshold",
    smoothness="jump",
    route_note="culls simplices guaranteed separated by the 1-Lipschitz SDF bound",
)
SDF_PGD_ACCEPT_SWITCH = SwitchDeclaration(
    "discretization.contact.sdf_pgd_step_accept",
    "trial SDF minus current SDF in monotone simplex PGD",
    smoothness="kink",
    route_note="accepts strictly descending barycentric PGD iterate or halves step size",
)

_INV_GOLDEN_RATIO = 0.5 * (math.sqrt(5.0) - 1.0)
_FALLBACK_RAW = (0.5718465865353257, 0.7055450997557186, 0.41856611625714474)
_FALLBACK_NORM = math.sqrt(sum(c * c for c in _FALLBACK_RAW))
_FALLBACK_UNIT = tuple(c / _FALLBACK_NORM for c in _FALLBACK_RAW)
_HIGHEST = jax.lax.Precision.HIGHEST


def _validate_int_range(
    value: object, name: str, *, minimum: int, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {value}.")
    return value


def _validate_real_range(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    strict_min: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {scalar}.")
    if minimum is not None:
        if strict_min and scalar <= minimum:
            raise ValueError(f"{name} must be > {minimum}; got {scalar}.")
        if not strict_min and scalar < minimum:
            raise ValueError(f"{name} must be >= {minimum}; got {scalar}.")
    if maximum is not None and scalar > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {scalar}.")
    return scalar


def _validate_single_analytic_policy(
    policy: CollisionFeaturePolicy, /
) -> CollisionFeaturePolicy:
    if (
        policy.vertex_count != 0
        or policy.edge_count != 0
        or policy.face_count != 0
        or policy.analytic_count != 1
    ):
        raise ValueError(
            "SubgridSDFContactGeometry requires exactly one analytic feature."
        )
    return policy


def _default_sdf_feature_policy(
    sdf: PreparedQuantizedSubgridSDF, /
) -> CollisionFeaturePolicy:
    return CollisionFeaturePolicy(
        np.asarray((0,), dtype=np.int64),
        np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        patch_ids=0,
        static_mask=False,
        proxy_error=sdf.quantization_error_bound,
        provenance_id=f"subgrid-sdf:{sdf.sdf_id}",
    )


def _normalize_float_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    return arr


@final
class SubgridSDFContactGeometry(AbstractImplicitContactGeometry):
    """Posed implicit contact geometry backed by a two-level quantized SDF.

    Carries ``ContactGuaranteeLevel.PRACTICAL_CONSERVATIVE`` together with the
    explicit ``quantization_error_bound`` in both ``quantization_error_bound``
    and ``feature_policy.proxy_error``.
    """

    __strict_contract__ = True

    sdf: PreparedQuantizedSubgridSDF
    position: Float[Literal[3]]
    orientation: Float[Literal[4]]
    gradient_floor: float = eqx.field(static=True)
    _feature_policy: CollisionFeaturePolicy
    _geometry_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        sdf: PreparedQuantizedSubgridSDF,
        /,
        *,
        position: ConvertibleToArray | None = None,
        orientation: ConvertibleToArray | None = None,
        gradient_floor: float = 1.0e-8,
        feature_policy: CollisionFeaturePolicy | None = None,
        geometry_id: str | None = None,
    ) -> None:
        pos = (
            jnp.zeros((3,), dtype=jnp.float64)
            if position is None
            else _normalize_float_array(position, "position")
        )
        if pos.shape != (3,):
            raise ValueError(f"position must have shape (3,); got {pos.shape}.")
        quat_raw = (
            jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=pos.dtype)
            if orientation is None
            else _normalize_float_array(orientation, "orientation").astype(pos.dtype)
        )
        if quat_raw.shape != (4,):
            raise ValueError(f"orientation must have shape (4,); got {quat_raw.shape}.")
        quat = _normalize_quaternion(quat_raw)
        floor = _validate_real_range(
            gradient_floor, "gradient_floor", minimum=0.0, strict_min=True
        )
        features = (
            _default_sdf_feature_policy(sdf)
            if feature_policy is None
            else _validate_single_analytic_policy(feature_policy)
        )
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "subgrid-sdf-contact-geometry",
                    "sdf_id": sdf.sdf_id,
                    "quantization_error_bound": sdf.quantization_error_bound,
                    "gradient_floor": floor,
                    "feature_policy": features.policy_id,
                }
            )
            if geometry_id is None
            else canonical_identifier(geometry_id, "geometry_id")
        )
        self.sdf = sdf
        self.position = pos
        self.orientation = quat
        self.gradient_floor = floor
        self._feature_policy = features
        self._geometry_id = identifier

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def geometry_id(self) -> str:
        return self._geometry_id

    @property
    def feature_policy(self) -> CollisionFeaturePolicy:
        return self._feature_policy

    @property
    def guarantee_level(self) -> ContactGuaranteeLevel:
        return ContactGuaranteeLevel.PRACTICAL_CONSERVATIVE

    @property
    def quantization_error_bound(self) -> float:
        return self.sdf.quantization_error_bound

    def with_pose(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
    ) -> SubgridSDFContactGeometry:
        """Return a copy at a differentiable rigid pose without changing identity."""
        pos = _normalize_float_array(position, "position")
        if pos.shape != (3,):
            raise ValueError(f"position must have shape (3,); got {pos.shape}.")
        quat_raw = _normalize_float_array(orientation, "orientation").astype(pos.dtype)
        if quat_raw.shape != (4,):
            raise ValueError(f"orientation must have shape (4,); got {quat_raw.shape}.")
        quat = _normalize_quaternion(quat_raw)
        return eqx.tree_at(
            lambda geom: (geom.position, geom.orientation),
            self,
            (pos, quat),
        )

    def _rotation(self, dtype: jnp.dtype, /) -> Array:
        return quaternion_rotation_matrix(self.orientation.astype(dtype))

    def world_to_local(self, points: Array, /) -> Array:
        dtype = points.dtype
        rot = self._rotation(dtype)
        pos_b = self.position.astype(dtype).reshape((1,) * (points.ndim - 1) + (3,))
        shifted = points - pos_b
        return contract("ji,...j->...i", rot, shifted, use_blas=False, precision=_HIGHEST)

    def local_to_world(self, points: Array, /) -> Array:
        dtype = points.dtype
        rot = self._rotation(dtype)
        rotated = contract(
            "ij,...j->...i", rot, points, use_blas=False, precision=_HIGHEST
        )
        pos_b = self.position.astype(dtype).reshape((1,) * (points.ndim - 1) + (3,))
        return rotated + pos_b

    def local_direction_to_world(self, directions: Array, /) -> Array:
        dtype = directions.dtype
        rot = self._rotation(dtype)
        return contract(
            "ij,...j->...i", rot, directions, use_blas=False, precision=_HIGHEST
        )

    def sample_world(self, points: ArrayLike, /) -> QuantizedSDFQueryResult:
        """Evaluate value, gradient, normal, and admissibility at world points."""
        pts = _normalize_float_array(points, "points")
        if pts.ndim < 1 or pts.shape[-1] != 3:
            raise ValueError(f"points must have trailing shape (3,); got {pts.shape}.")
        local_pts = self.world_to_local(pts)
        res = sample_quantized_subgrid_sdf(
            self.sdf, local_pts, gradient_floor=self.gradient_floor
        )
        return QuantizedSDFQueryResult(
            distance=res.distance,
            gradient=self.local_direction_to_world(res.gradient),
            normal=self.local_direction_to_world(res.normal),
            in_bounds=res.in_bounds,
            used_subgrid=res.used_subgrid,
            degenerate_gradient=res.degenerate_gradient,
            quantization_error_bound=res.quantization_error_bound,
            admissibility=res.admissibility,
        )

    def signed_distance(self, points: ArrayLike, /) -> Array:
        return self.sample_world(points).distance

    def normal(self, points: ArrayLike, /) -> Array:
        return self.sample_world(points).normal

    def bounds(self, /) -> tuple[Array, Array]:
        dtype = self.position.dtype
        lo = self.sdf.lower_bound.astype(dtype)
        hi = self.sdf.upper_bound.astype(dtype)
        corners = jnp.stack(
            (
                jnp.stack((lo[0], lo[1], lo[2])),
                jnp.stack((hi[0], lo[1], lo[2])),
                jnp.stack((lo[0], hi[1], lo[2])),
                jnp.stack((hi[0], hi[1], lo[2])),
                jnp.stack((lo[0], lo[1], hi[2])),
                jnp.stack((hi[0], lo[1], hi[2])),
                jnp.stack((lo[0], hi[1], hi[2])),
                jnp.stack((hi[0], hi[1], hi[2])),
            ),
            axis=0,
        )
        world_corners = self.local_to_world(corners)
        return jnp.min(world_corners, axis=0), jnp.max(world_corners, axis=0)


@final
class SDFNarrowphasePolicy(StrictModule, NonTrainableState):
    """Fixed-iteration policy governing analytic-simplex SDF narrowphase."""

    contact_distance: float = eqx.field(static=True)
    cull_margin: float = eqx.field(static=True)
    golden_section_iterations: int = eqx.field(static=True)
    pgd_iterations: int = eqx.field(static=True)
    pgd_step_size: float = eqx.field(static=True)
    pgd_decay: float = eqx.field(static=True)
    triangle_refinement_levels: int = eqx.field(static=True)
    triangle_refinement_ratio: float = eqx.field(static=True)
    triangle_max_candidates: int = eqx.field(static=True)
    gradient_floor: float = eqx.field(static=True)
    cluster_normal_dot: float = eqx.field(static=True)
    max_contacts_per_cluster: int = eqx.field(static=True)
    max_clusters: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        contact_distance: float = 0.0,
        cull_margin: float = 0.0,
        golden_section_iterations: int = 16,
        pgd_iterations: int = 32,
        pgd_step_size: float = 0.35,
        pgd_decay: float = 0.5,
        triangle_refinement_levels: int = 2,
        triangle_refinement_ratio: float = 0.0625,
        triangle_max_candidates: int = 8,
        gradient_floor: float = 1.0e-6,
        cluster_normal_dot: float = 0.95,
        max_contacts_per_cluster: int = 4,
        max_clusters: int = 8,
    ) -> None:
        c_dist = _validate_real_range(contact_distance, "contact_distance", minimum=0.0)
        c_margin = _validate_real_range(cull_margin, "cull_margin", minimum=0.0)
        gs_iters = _validate_int_range(
            golden_section_iterations, "golden_section_iterations", minimum=1
        )
        pgd_iters = _validate_int_range(pgd_iterations, "pgd_iterations", minimum=1)
        step = _validate_real_range(
            pgd_step_size, "pgd_step_size", minimum=0.0, strict_min=True
        )
        decay = _validate_real_range(
            pgd_decay, "pgd_decay", minimum=0.0, strict_min=True, maximum=1.0
        )
        ref_levels = _validate_int_range(
            triangle_refinement_levels,
            "triangle_refinement_levels",
            minimum=0,
            maximum=4,
        )
        ref_ratio = _validate_real_range(
            triangle_refinement_ratio,
            "triangle_refinement_ratio",
            minimum=0.0,
            strict_min=True,
        )
        max_cand = _validate_int_range(
            triangle_max_candidates, "triangle_max_candidates", minimum=1
        )
        g_floor = _validate_real_range(
            gradient_floor, "gradient_floor", minimum=0.0, strict_min=True
        )
        n_dot = _validate_real_range(
            cluster_normal_dot,
            "cluster_normal_dot",
            minimum=-1.0,
            strict_min=True,
            maximum=1.0,
        )
        max_per = _validate_int_range(
            max_contacts_per_cluster, "max_contacts_per_cluster", minimum=1
        )
        max_cl = _validate_int_range(max_clusters, "max_clusters", minimum=1)

        self.contact_distance = c_dist
        self.cull_margin = c_margin
        self.golden_section_iterations = gs_iters
        self.pgd_iterations = pgd_iters
        self.pgd_step_size = step
        self.pgd_decay = decay
        self.triangle_refinement_levels = ref_levels
        self.triangle_refinement_ratio = ref_ratio
        self.triangle_max_candidates = max_cand
        self.gradient_floor = g_floor
        self.cluster_normal_dot = n_dot
        self.max_contacts_per_cluster = max_per
        self.max_clusters = max_cl
        self.policy_id = canonical_fingerprint(
            {
                "kind": "sdf-narrowphase-policy",
                "contact_distance": c_dist,
                "cull_margin": c_margin,
                "golden_section_iterations": gs_iters,
                "pgd_iterations": pgd_iters,
                "pgd_step_size": step,
                "pgd_decay": decay,
                "triangle_refinement_levels": ref_levels,
                "triangle_refinement_ratio": ref_ratio,
                "triangle_max_candidates": max_cand,
                "gradient_floor": g_floor,
                "cluster_normal_dot": n_dot,
                "max_contacts_per_cluster": max_per,
                "max_clusters": max_cl,
            }
        )


@final
class SDFContactWitnessResult(StrictModule):
    """Witness points, outward normal, separation, and evidence for SDF narrowphase."""

    __strict_contract__ = True

    witness_point: Float[ContactBatchDims, Literal[3]]
    surface_point: Float[ContactBatchDims, Literal[3]]
    normal: Float[ContactBatchDims, Literal[3]]
    signed_distance: Float[ContactBatchDims]
    active: Bool[ContactBatchDims]
    culled: Bool[ContactBatchDims]
    medial_axis_fallback: Bool[ContactBatchDims]
    cluster_overflow: Bool[Scalar]
    barycentric: Float[ContactBatchDims, AnyDim]
    quantization_error_bound: Float[Scalar]
    admissibility: AdmissibilityHeader


type SDFTarget = PreparedQuantizedSubgridSDF | SubgridSDFContactGeometry


def _unwrap_target(
    target: SDFTarget, /
) -> tuple[PreparedQuantizedSubgridSDF, SubgridSDFContactGeometry | None]:
    if isinstance(target, SubgridSDFContactGeometry):
        return target.sdf, target
    return target, None


def _to_local(geom: SubgridSDFContactGeometry | None, points: Array, /) -> Array:
    if geom is None:
        return points
    return geom.world_to_local(points)


def _from_local_result(
    geom: SubgridSDFContactGeometry | None,
    witness_local: Array,
    surface_local: Array,
    normal_local: Array,
    /,
) -> tuple[Array, Array, Array]:
    if geom is None:
        return witness_local, surface_local, normal_local
    return (
        geom.local_to_world(witness_local),
        geom.local_to_world(surface_local),
        geom.local_direction_to_world(normal_local),
    )


def _fallback_unit(dtype: jnp.dtype, shape: tuple[int, ...], /) -> Array:
    return jnp.broadcast_to(jnp.asarray(_FALLBACK_UNIT, dtype=dtype), shape)


def _resolve_normal_and_medial(
    sample: QuantizedSDFQueryResult,
    gradient_floor: float,
    /,
) -> tuple[Array, Array]:
    """Normalize SDF gradient with explicit medial-axis fallback detection."""
    dtype = sample.gradient.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    floor = jnp.asarray(gradient_floor, dtype=dtype)
    grad = sample.gradient
    g_norm = safe_norm(grad, axis=-1, keepdims=True)
    finite_grad = jnp.all(jnp.isfinite(grad), axis=-1)
    is_medial = (~finite_grad) | (g_norm[..., 0] < floor)
    fallback = _fallback_unit(dtype, grad.shape)
    safe_unit = grad / domain_guard(~is_medial[..., None], g_norm, one)
    normal = switch_where(
        SDF_MEDIAL_AXIS_SWITCH.owner,
        is_medial[..., None],
        fallback,
        safe_unit,
        indicator=g_norm[..., 0] - floor,
        resolution=floor,
    )
    return normal, is_medial


def _project_simplex(weights: Array, /) -> Array:
    """Exact Euclidean projection onto the unit probability simplex."""
    dtype = weights.dtype
    dim = weights.shape[-1]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    sorted_w = jnp.sort(weights, axis=-1)[..., ::-1]
    cumsum = jnp.cumsum(sorted_w, axis=-1) - one
    indices = jnp.arange(1, dim + 1, dtype=dtype).reshape(
        (1,) * (weights.ndim - 1) + (dim,)
    )
    cond = (sorted_w - cumsum / indices) > zero
    rho = jnp.sum(cond, axis=-1, keepdims=True, dtype=jnp.int32)
    rho_idx = jnp.maximum(rho - jnp.int32(1), jnp.int32(0))
    theta = jnp.take_along_axis(cumsum, rho_idx, axis=-1) / jnp.maximum(
        rho.astype(dtype), one
    )
    return jnp.maximum(weights - theta, zero)


def _build_witness_result(
    sdf: PreparedQuantizedSubgridSDF,
    geom: SubgridSDFContactGeometry | None,
    witness_local: Array,
    barycentric: Array,
    culled: Array,
    policy: SDFNarrowphasePolicy,
    kernel_name: str,
    /,
) -> SDFContactWitnessResult:
    dtype = witness_local.dtype
    sample = sample_quantized_subgrid_sdf(
        sdf, witness_local, gradient_floor=policy.gradient_floor
    )
    normal_local, is_medial = _resolve_normal_and_medial(sample, policy.gradient_floor)
    distance = sample.distance
    surface_local = witness_local - distance[..., None] * normal_local
    witness_out, surface_out, normal_out = _from_local_result(
        geom, witness_local, surface_local, normal_local
    )
    finite = (
        jnp.isfinite(distance)
        & jnp.all(jnp.isfinite(witness_out), axis=-1)
        & jnp.all(jnp.isfinite(normal_out), axis=-1)
    )
    cutoff = jnp.asarray(policy.contact_distance, dtype=dtype)
    active = finite & (~culled) & (distance <= cutoff)
    effective_medial = finite & (~culled) & is_medial
    reason_bits = reason_bits_where(
        finite, AdmissibilityReason.NONFINITE
    ) | reason_bits_where(~effective_medial, SDFNarrowphaseReason.MEDIAL_AXIS_FALLBACK)
    margin = jnp.where(
        finite,
        jnp.where(
            effective_medial,
            jnp.asarray(-1.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
        ),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reason_bits,
        f"sdf-narrowphase.{kernel_name}:{sdf.sdf_id}",
        policy.policy_id,
    )
    return SDFContactWitnessResult(
        witness_point=witness_out,
        surface_point=surface_out,
        normal=normal_out,
        signed_distance=distance,
        active=active,
        culled=culled,
        medial_axis_fallback=effective_medial,
        cluster_overflow=jnp.asarray(False, dtype=jnp.bool_),
        barycentric=barycentric,
        quantization_error_bound=jnp.asarray(sdf.quantization_error_bound, dtype=dtype),
        admissibility=admissibility,
    )


@checked
def vertex_sdf_contact(
    sdf: SDFTarget,
    vertices: ArrayLike,
    /,
    *,
    policy: SDFNarrowphasePolicy = SDFNarrowphasePolicy(),
) -> SDFContactWitnessResult:
    """Evaluate point-vs-SDF contact witnesses with explicit medial-axis detection."""
    sdf_raw, geom = _unwrap_target(sdf)
    pts = _normalize_float_array(vertices, "vertices")
    if pts.ndim < 1 or pts.shape[-1] != 3:
        raise ValueError(f"vertices must have trailing shape (3,); got {pts.shape}.")
    local_pts = _to_local(geom, pts)
    leading = local_pts.shape[:-1]
    bary = jnp.ones((*leading, 1), dtype=local_pts.dtype)
    culled = jnp.zeros(leading, dtype=jnp.bool_)
    return _build_witness_result(sdf_raw, geom, local_pts, bary, culled, policy, "vertex")


def _segment_golden_section_t(
    sdf: PreparedQuantizedSubgridSDF,
    v0: Array,
    v1: Array,
    policy: SDFNarrowphasePolicy,
    /,
) -> Array:
    """Find minimizing parameter ``t in [0, 1]`` along segment ``(v0, v1)``."""
    dtype = v0.dtype
    leading = v0.shape[:-1]
    zero = jnp.zeros(leading, dtype=dtype)
    one = jnp.ones(leading, dtype=dtype)
    inv_gr = jnp.asarray(_INV_GOLDEN_RATIO, dtype=dtype)

    def eval_at(t_val: Array) -> Array:
        p = (one - t_val)[..., None] * v0 + t_val[..., None] * v1
        return sample_quantized_subgrid_sdf(
            sdf, p, gradient_floor=policy.gradient_floor
        ).distance

    a0 = zero
    b0 = one
    c0 = b0 - (b0 - a0) * inv_gr
    d0 = a0 + (b0 - a0) * inv_gr
    fc0 = eval_at(c0)
    fd0 = eval_at(d0)

    def body(
        _step: Array,
        state: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        a, b, c, d, fc, fd = state
        choose_left = fc < fd
        a_next = switch_where(
            SDF_GOLDEN_SECTION_SWITCH.owner, choose_left, a, c, indicator=fc - fd
        )
        b_next = jnp.where(choose_left, d, b)
        c_new = b_next - (b_next - a_next) * inv_gr
        d_new = a_next + (b_next - a_next) * inv_gr
        t_eval = jnp.where(choose_left, c_new, d_new)
        f_eval = eval_at(t_eval)
        c_next = jnp.where(choose_left, c_new, d)
        d_next = jnp.where(choose_left, c, d_new)
        fc_next = jnp.where(choose_left, f_eval, fd)
        fd_next = jnp.where(choose_left, fc, f_eval)
        return (a_next, b_next, c_next, d_next, fc_next, fd_next)

    a_f, b_f, _, _, _, _ = jax.lax.fori_loop(
        0, policy.golden_section_iterations, body, (a0, b0, c0, d0, fc0, fd0)
    )
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    t_mid = half * (a_f + b_f)
    f_mid = eval_at(t_mid)

    # Safeguarded evenly-spaced parabolic polish on (a_f, t_mid, b_f).
    fa = eval_at(a_f)
    fb = eval_at(b_f)
    h = half * (b_f - a_f)
    curv = fa - two * f_mid + fb
    is_convex = curv > jnp.asarray(1.0e-15, dtype=dtype)
    safe_curv = jnp.where(is_convex, curv, one)
    t_para = jnp.clip(t_mid - half * h * (fb - fa) / safe_curv, a_f, b_f)
    f_para = eval_at(t_para)
    use_para = is_convex & jnp.isfinite(f_para) & (f_para < f_mid)
    t_int = jnp.where(use_para, t_para, t_mid)
    f_int = jnp.where(use_para, f_para, f_mid)

    # Compare interior minimizer against exact endpoints t=0 and t=1.
    f0 = eval_at(zero)
    f1 = eval_at(one)
    t_best = jnp.where(f0 < f_int, zero, t_int)
    f_best = jnp.where(f0 < f_int, f0, f_int)
    t_best = jnp.where(f1 < f_best, one, t_best)
    return jax.lax.stop_gradient(t_best)


@checked
def segment_sdf_contact(
    sdf: SDFTarget,
    start: ArrayLike,
    end: ArrayLike,
    /,
    *,
    policy: SDFNarrowphasePolicy = SDFNarrowphasePolicy(),
) -> SDFContactWitnessResult:
    """Minimize SDF along segments ``(start, end)`` via Golden Section search."""
    sdf_raw, geom = _unwrap_target(sdf)
    v0 = _normalize_float_array(start, "start")
    v1 = _normalize_float_array(end, "end").astype(v0.dtype)
    if v0.shape != v1.shape or v0.ndim < 1 or v0.shape[-1] != 3:
        raise ValueError(
            f"start and end must share shape (..., 3); got {v0.shape} and {v1.shape}."
        )
    v0_loc = _to_local(geom, v0)
    v1_loc = _to_local(geom, v1)
    t_opt = _segment_golden_section_t(sdf_raw, v0_loc, v1_loc, policy)
    one = jnp.asarray(1.0, dtype=v0_loc.dtype)
    w0 = one - t_opt
    witness_loc = w0[..., None] * v0_loc + t_opt[..., None] * v1_loc
    bary = jnp.stack((w0, t_opt), axis=-1)
    culled = jnp.zeros(v0_loc.shape[:-1], dtype=jnp.bool_)
    return _build_witness_result(
        sdf_raw, geom, witness_loc, bary, culled, policy, "segment"
    )


def _simplex_pgd_single(
    sdf: PreparedQuantizedSubgridSDF,
    vertices: Array,
    policy: SDFNarrowphasePolicy,
    /,
) -> tuple[Array, Array]:
    """Scale-invariant monotone projected gradient descent on a k-simplex.

    ``vertices`` has shape ``(K, 3)`` with ``K = 3`` (triangle) or ``K = 4``
    (tetrahedron). Returns ``(w_best, d_best)`` with stopped gradient on ``w``.
    """
    dtype = vertices.dtype
    k = vertices.shape[0]
    one = jnp.asarray(1.0, dtype=dtype)
    floor = jnp.asarray(policy.gradient_floor, dtype=dtype)
    dir_floor = jnp.asarray(1.0e-12, dtype=dtype)
    centroid = jnp.mean(vertices, axis=0)
    candidates_p = jnp.concatenate((vertices, centroid[None, :]), axis=0)
    candidates_w = jnp.concatenate(
        (
            jnp.eye(k, dtype=dtype),
            jnp.full((1, k), one / jnp.asarray(k, dtype=dtype), dtype=dtype),
        ),
        axis=0,
    )
    init_sample = sample_quantized_subgrid_sdf(
        sdf, candidates_p, gradient_floor=policy.gradient_floor
    )
    best_init = jnp.argmin(init_sample.distance)
    w0 = candidates_w[best_init]
    p0 = candidates_p[best_init]
    d0 = init_sample.distance[best_init]
    g0 = init_sample.gradient[best_init]

    step0 = jnp.asarray(policy.pgd_step_size, dtype=dtype)
    decay = jnp.asarray(policy.pgd_decay, dtype=dtype)
    fallback = _fallback_unit(dtype, (3,))

    def body(
        _iter: Array,
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        w, p, d_cur, g_cur, step = state
        g_norm = safe_norm(g_cur)
        g_ok = jnp.all(jnp.isfinite(g_cur)) & (g_norm >= floor)
        g_unit = jnp.where(g_ok, g_cur / domain_guard(g_ok, g_norm, one), fallback)
        # Project negative barycentric gradient onto the active simplex tangent cone
        # via a small probe projection so blocked boundary components (e.g. w_k = 0)
        # never starve motion along active faces or edges.
        dfdw = jnp.sum((vertices - p[None, :]) * g_unit[None, :], axis=-1)
        dfdw_tangent = dfdw - jnp.mean(dfdw)
        raw_norm = safe_norm(dfdw_tangent)
        probe_alpha = jnp.asarray(1.0e-4, dtype=dtype) / jnp.maximum(raw_norm, dir_floor)
        cone_step = _project_simplex(w - probe_alpha * dfdw) - w
        cone_norm = safe_norm(cone_step)
        has_slope = cone_norm > dir_floor
        step_dir = jnp.where(
            has_slope,
            cone_step / domain_guard(has_slope, cone_norm, one),
            cone_step,
        )
        w_trial = _project_simplex(w + step * step_dir)
        p_trial = contract(
            "k,kd->d", w_trial, vertices, use_blas=False, precision=_HIGHEST
        )
        trial = sample_quantized_subgrid_sdf(
            sdf, p_trial, gradient_floor=policy.gradient_floor
        )
        accept = jnp.isfinite(trial.distance) & (trial.distance < d_cur)
        w_next = switch_where(
            SDF_PGD_ACCEPT_SWITCH.owner,
            accept,
            w_trial,
            w,
            indicator=d_cur - trial.distance,
        )
        p_next = jnp.where(accept, p_trial, p)
        d_next = jnp.where(accept, trial.distance, d_cur)
        g_next = jnp.where(accept, trial.gradient, g_cur)
        step_next = jnp.where(accept, step, step * decay)
        return (w_next, p_next, d_next, g_next, step_next)

    w_final, _p_final, d_final, _g_final, _step_final = jax.lax.fori_loop(
        0, policy.pgd_iterations, body, (w0, p0, d0, g0, step0)
    )
    return jax.lax.stop_gradient(w_final), d_final


def _quaternary_subtriangle_matrices(levels: int, /) -> np.ndarray:
    """Precompute ``(4**levels, 3, 3)`` barycentric maps for 1-to-4 subdivision."""
    mats = np.eye(3, dtype=np.float64)[None, :, :]
    for _ in range(levels):
        a = mats[:, 0, :]
        b = mats[:, 1, :]
        c = mats[:, 2, :]
        mab = 0.5 * (a + b)
        mbc = 0.5 * (b + c)
        mca = 0.5 * (c + a)
        children = np.concatenate(
            (
                np.stack((a, mab, mca), axis=1),
                np.stack((mab, b, mbc), axis=1),
                np.stack((mca, mbc, c), axis=1),
                np.stack((mab, mbc, mca), axis=1),
            ),
            axis=0,
        )
        mats = children
    return mats


def _triangle_solve_single(
    sdf: PreparedQuantizedSubgridSDF,
    tri: Array,
    policy: SDFNarrowphasePolicy,
    sub_matrices: Array,
    /,
) -> tuple[Array, Array]:
    """Solve one triangle against SDF with spherical cull, 1-to-4 refinement, and PGD."""
    dtype = tri.dtype
    cull_thresh = jnp.asarray(
        policy.contact_distance + policy.cull_margin + sdf.quantization_error_bound,
        dtype=dtype,
    )
    centroid = jnp.mean(tri, axis=0)
    radius = jnp.max(safe_norm(tri - centroid[None, :], axis=-1))
    d_cent = sample_quantized_subgrid_sdf(
        sdf, centroid, gradient_floor=policy.gradient_floor
    ).distance
    parent_culled = switch_where(
        SDF_SPHERICAL_CULL_SWITCH.owner,
        d_cent > (radius + cull_thresh),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
        indicator=d_cent - (radius + cull_thresh),
    )

    if policy.triangle_refinement_levels == 0:
        w_direct, _ = _simplex_pgd_single(sdf, tri, policy)
        w_out = jnp.where(
            parent_culled,
            jnp.full((3,), jnp.asarray(1.0 / 3.0, dtype=dtype), dtype=dtype),
            w_direct,
        )
        return w_out, parent_culled

    span = sdf.upper_bound.astype(dtype) - sdf.lower_bound.astype(dtype)
    sdf_diag_sq = jnp.sum(span * span)
    e01 = jnp.sum((tri[1] - tri[0]) ** 2)
    e12 = jnp.sum((tri[2] - tri[1]) ** 2)
    e20 = jnp.sum((tri[0] - tri[2]) ** 2)
    max_edge_sq = jnp.maximum(jnp.maximum(e01, e12), e20)
    needs_refine = (~parent_culled) & (
        max_edge_sq
        > jnp.asarray(policy.triangle_refinement_ratio, dtype=dtype) * sdf_diag_sq
    )

    # Evaluate circumscribed-sphere lower bounds on all 4^L sub-triangles.
    sub_verts = contract(
        "kij,jd->kid", sub_matrices, tri, use_blas=False, precision=_HIGHEST
    )
    sub_centroids = jnp.mean(sub_verts, axis=1)
    sub_radii = jnp.max(
        safe_norm(sub_verts - sub_centroids[:, None, :], axis=-1), axis=-1
    )
    sub_d = sample_quantized_subgrid_sdf(
        sdf, sub_centroids, gradient_floor=policy.gradient_floor
    ).distance
    sub_lb = sub_d - sub_radii
    sub_culled = sub_lb > cull_thresh
    all_sub_culled = jnp.all(sub_culled)
    effective_culled = parent_culled | (needs_refine & all_sub_culled)

    num_sub = sub_matrices.shape[0]
    k_cand = min(num_sub, policy.triangle_max_candidates)
    _, top_idx = jax.lax.top_k(-sub_lb, k_cand)
    cand_mats = sub_matrices[top_idx]
    identity = jnp.eye(3, dtype=dtype)
    cand_mats = jnp.where(needs_refine, cand_mats, identity[None, :, :])
    cand_verts = contract(
        "kij,jd->kid", cand_mats, tri, use_blas=False, precision=_HIGHEST
    )
    cand_w_sub, cand_d = jax.vmap(lambda v_sub: _simplex_pgd_single(sdf, v_sub, policy))(
        cand_verts
    )
    cand_valid = jnp.where(
        needs_refine,
        ~sub_culled[top_idx],
        jnp.arange(k_cand, dtype=jnp.int32) == jnp.int32(0),
    )
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    masked_d = jnp.where(cand_valid, cand_d, inf)
    best_slot = jnp.argmin(masked_d)
    w_parent = contract(
        "i,ij->j",
        cand_w_sub[best_slot],
        cand_mats[best_slot],
        use_blas=False,
        precision=_HIGHEST,
    )
    w_out = jnp.where(
        effective_culled,
        jnp.full((3,), jnp.asarray(1.0 / 3.0, dtype=dtype), dtype=dtype),
        w_parent,
    )
    return jax.lax.stop_gradient(w_out), effective_culled


@checked
def triangle_sdf_contact(
    sdf: SDFTarget,
    v0: ArrayLike,
    v1: ArrayLike,
    v2: ArrayLike,
    /,
    *,
    policy: SDFNarrowphasePolicy = SDFNarrowphasePolicy(),
) -> SDFContactWitnessResult:
    """Evaluate triangle-vs-SDF contacts via spherical cull, 1-to-4 refinement, and 2-simplex PGD."""
    sdf_raw, geom = _unwrap_target(sdf)
    a = _normalize_float_array(v0, "v0")
    b = _normalize_float_array(v1, "v1").astype(a.dtype)
    c = _normalize_float_array(v2, "v2").astype(a.dtype)
    if a.shape != b.shape or a.shape != c.shape or a.ndim < 1 or a.shape[-1] != 3:
        raise ValueError("v0, v1, v2 must share shape (..., 3).")
    a_loc = _to_local(geom, a)
    b_loc = _to_local(geom, b)
    c_loc = _to_local(geom, c)
    leading = a_loc.shape[:-1]
    tris = jnp.stack((a_loc, b_loc, c_loc), axis=-2).reshape((-1, 3, 3))
    sub_mats = jnp.asarray(
        _quaternary_subtriangle_matrices(policy.triangle_refinement_levels),
        dtype=a_loc.dtype,
    )
    bary_flat, culled_flat = jax.vmap(
        lambda tri: _triangle_solve_single(sdf_raw, tri, policy, sub_mats)
    )(tris)
    bary = bary_flat.reshape((*leading, 3))
    culled = culled_flat.reshape(leading)
    witness_loc = bary[..., 0:1] * a_loc + bary[..., 1:2] * b_loc + bary[..., 2:3] * c_loc
    return _build_witness_result(
        sdf_raw, geom, witness_loc, bary, culled, policy, "triangle"
    )


def _tetrahedron_solve_single(
    sdf: PreparedQuantizedSubgridSDF,
    tet: Array,
    policy: SDFNarrowphasePolicy,
    /,
) -> tuple[Array, Array]:
    """Solve one tetrahedron against SDF with spherical cull and 3-simplex PGD."""
    dtype = tet.dtype
    cull_thresh = jnp.asarray(
        policy.contact_distance + policy.cull_margin + sdf.quantization_error_bound,
        dtype=dtype,
    )
    centroid = jnp.mean(tet, axis=0)
    radius = jnp.max(safe_norm(tet - centroid[None, :], axis=-1))
    d_cent = sample_quantized_subgrid_sdf(
        sdf, centroid, gradient_floor=policy.gradient_floor
    ).distance
    culled = switch_where(
        SDF_SPHERICAL_CULL_SWITCH.owner,
        d_cent > (radius + cull_thresh),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
        indicator=d_cent - (radius + cull_thresh),
    )
    w_opt, _ = _simplex_pgd_single(sdf, tet, policy)
    w_out = jnp.where(
        culled,
        jnp.full((4,), jnp.asarray(0.25, dtype=dtype), dtype=dtype),
        w_opt,
    )
    return jax.lax.stop_gradient(w_out), culled


@checked
def tetrahedron_sdf_contact(
    sdf: SDFTarget,
    v0: ArrayLike,
    v1: ArrayLike,
    v2: ArrayLike,
    v3: ArrayLike,
    /,
    *,
    policy: SDFNarrowphasePolicy = SDFNarrowphasePolicy(),
) -> SDFContactWitnessResult:
    """Evaluate tetrahedron-vs-SDF contacts via spherical cull and 3-simplex PGD."""
    sdf_raw, geom = _unwrap_target(sdf)
    a = _normalize_float_array(v0, "v0")
    b = _normalize_float_array(v1, "v1").astype(a.dtype)
    c = _normalize_float_array(v2, "v2").astype(a.dtype)
    d = _normalize_float_array(v3, "v3").astype(a.dtype)
    if (
        a.shape != b.shape
        or a.shape != c.shape
        or a.shape != d.shape
        or a.ndim < 1
        or a.shape[-1] != 3
    ):
        raise ValueError("v0, v1, v2, v3 must share shape (..., 3).")
    a_loc = _to_local(geom, a)
    b_loc = _to_local(geom, b)
    c_loc = _to_local(geom, c)
    d_loc = _to_local(geom, d)
    leading = a_loc.shape[:-1]
    tets = jnp.stack((a_loc, b_loc, c_loc, d_loc), axis=-2).reshape((-1, 4, 3))
    bary_flat, culled_flat = jax.vmap(
        lambda tet: _tetrahedron_solve_single(sdf_raw, tet, policy)
    )(tets)
    bary = bary_flat.reshape((*leading, 4))
    culled = culled_flat.reshape(leading)
    witness_loc = (
        bary[..., 0:1] * a_loc
        + bary[..., 1:2] * b_loc
        + bary[..., 2:3] * c_loc
        + bary[..., 3:4] * d_loc
    )
    return _build_witness_result(
        sdf_raw, geom, witness_loc, bary, culled, policy, "tetrahedron"
    )


def _reduce_cluster_contacts(
    points: Array,
    distances: Array,
    in_cluster: Array,
    root_normal: Array,
    max_per_cluster: int,
    /,
) -> tuple[Array, Array]:
    """Select up to ``max_per_cluster`` extremal + deepest points in one normal cluster."""
    dtype = points.dtype
    count = points.shape[0]
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    zero_i = jnp.int32(0)
    indices_all = jnp.arange(count, dtype=jnp.int32)

    # Slot 0: globally deepest point in cluster.
    has_0 = jnp.any(in_cluster)
    idx0 = jnp.argmin(jnp.where(in_cluster, distances, inf)).astype(jnp.int32)
    p0 = points[idx0]
    rem1 = in_cluster & (indices_all != idx0)

    # Slot 1: farthest point from p0 projected onto tangent plane of root_normal.
    has_1 = jnp.any(rem1)
    diff0 = points - p0[None, :]
    proj0 = jnp.sum(diff0 * root_normal[None, :], axis=-1)
    tan_sq = jnp.sum(diff0 * diff0, axis=-1) - proj0 * proj0
    idx1 = jnp.argmax(jnp.where(rem1, tan_sq, neg_inf)).astype(jnp.int32)
    p1 = points[idx1]
    rem2 = rem1 & (indices_all != idx1)

    # Slots 2 and 3: extreme positive/negative offsets orthogonal to (p1 - p0) in tangent plane.
    seg_normal = jnp.cross(p1 - p0, root_normal)
    signed_lat = jnp.sum(diff0 * seg_normal[None, :], axis=-1)
    has_2 = jnp.any(rem2)
    idx2 = jnp.argmax(jnp.where(rem2, signed_lat, neg_inf)).astype(jnp.int32)
    rem3 = rem2 & (indices_all != idx2)
    has_3 = jnp.any(rem3)
    idx3 = jnp.argmin(jnp.where(rem3, signed_lat, inf)).astype(jnp.int32)

    base_idx = jnp.stack((idx0, idx1, idx2, idx3), axis=0)
    base_valid = jnp.stack((has_0, has_1, has_2, has_3), axis=0)
    if max_per_cluster <= 4:
        return base_idx[:max_per_cluster], base_valid[:max_per_cluster]

    # Fill extra slots (> 4) greedily by deepest remaining candidates in cluster.
    extra = max_per_cluster - 4
    rem_init = rem3 & (indices_all != idx3)
    extra_idx0 = jnp.zeros((extra,), dtype=jnp.int32)
    extra_val0 = jnp.zeros((extra,), dtype=jnp.bool_)

    def fill_extra(
        slot: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        rem, e_idx, e_val = carry
        has_any = jnp.any(rem)
        pick = jnp.argmin(jnp.where(rem, distances, inf)).astype(jnp.int32)
        e_idx = e_idx.at[slot].set(jnp.where(has_any, pick, zero_i))
        e_val = e_val.at[slot].set(has_any)
        rem = rem & (indices_all != pick)
        return (rem, e_idx, e_val)

    _, extra_idx, extra_val = jax.lax.fori_loop(
        0, extra, fill_extra, (rem_init, extra_idx0, extra_val0)
    )
    return (
        jnp.concatenate((base_idx, extra_idx), axis=0),
        jnp.concatenate((base_valid, extra_val), axis=0),
    )


def _normal_clustered_reduction(
    witness_points: Array,
    surface_points: Array,
    normals: Array,
    distances: Array,
    active: Array,
    medial: Array,
    barycentric: Array,
    policy: SDFNarrowphasePolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Fixed-capacity greedy normal clustering and 4-point contact reduction."""
    dtype = distances.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    n_clusters = policy.max_clusters
    k_per = policy.max_contacts_per_cluster
    dot_thresh = jnp.asarray(policy.cluster_normal_dot, dtype=dtype)

    out_idx0 = jnp.zeros((n_clusters, k_per), dtype=jnp.int32)
    out_val0 = jnp.zeros((n_clusters, k_per), dtype=jnp.bool_)

    def cluster_step(
        c_idx: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        unassigned, slot_idx, slot_val = carry
        seed = jnp.argmin(jnp.where(unassigned, distances, inf)).astype(jnp.int32)
        root_n = normals[seed]
        dots = jnp.sum(normals * root_n[None, :], axis=-1)
        in_cluster = unassigned & (dots >= dot_thresh)
        picks, valid_picks = _reduce_cluster_contacts(
            witness_points, distances, in_cluster, root_n, k_per
        )
        slot_idx = slot_idx.at[c_idx].set(picks)
        slot_val = slot_val.at[c_idx].set(valid_picks)
        next_unassigned = unassigned & (~in_cluster)
        return (next_unassigned, slot_idx, slot_val)

    rem_unassigned, flat_idx_2d, flat_val_2d = jax.lax.fori_loop(
        0, n_clusters, cluster_step, (active, out_idx0, out_val0)
    )
    cluster_overflow = jnp.any(rem_unassigned)
    flat_idx = flat_idx_2d.reshape((-1,))
    flat_val = flat_val_2d.reshape((-1,))
    return (
        witness_points[flat_idx],
        surface_points[flat_idx],
        normals[flat_idx],
        distances[flat_idx],
        flat_val,
        medial[flat_idx] & flat_val,
        barycentric[flat_idx],
        cluster_overflow,
    )


def _validate_mesh_arrays(
    vertices: ArrayLike, faces: ArrayLike, prefix: str, /
) -> tuple[Array, Array]:
    verts = _normalize_float_array(vertices, f"{prefix}_vertices")
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0:
        raise ValueError(
            f"{prefix}_vertices must have shape (num_vertices > 0, 3); got {verts.shape}."
        )
    face_arr = jnp.asarray(faces)
    if face_arr.dtype == jnp.bool_ or not jnp.issubdtype(face_arr.dtype, jnp.integer):
        raise TypeError(f"{prefix}_faces must be an integer array.")
    face_i32 = face_arr.astype(jnp.int32)
    if face_i32.ndim != 2 or face_i32.shape[1] != 3 or face_i32.shape[0] == 0:
        raise ValueError(
            f"{prefix}_faces must have shape (num_faces > 0, 3); got {face_i32.shape}."
        )
    return verts, face_i32


@checked
def mesh_sdf_contact(
    sdf_a: SDFTarget,
    vertices_a: ArrayLike,
    faces_a: ArrayLike,
    sdf_b: SDFTarget,
    vertices_b: ArrayLike,
    faces_b: ArrayLike,
    /,
    *,
    policy: SDFNarrowphasePolicy = SDFNarrowphasePolicy(),
) -> SDFContactWitnessResult:
    """Symmetric two-pass mesh-vs-SDF narrowphase with normal-clustered 4-point reduction.

    Pass 1 evaluates triangles of mesh B against SDF A; pass 2 evaluates
    triangles of mesh A against SDF B and flips normals so all contacts share
    the unified A -> B normal orientation (``witness_point`` on B,
    ``surface_point`` on A). Candidates are clustered by normal similarity and
    reduced to a fixed-capacity contact manifold of shape
    ``(policy.max_clusters * policy.max_contacts_per_cluster,)``.
    """
    verts_a, faces_a_i32 = _validate_mesh_arrays(vertices_a, faces_a, "mesh_a")
    verts_b, faces_b_i32 = _validate_mesh_arrays(vertices_b, faces_b, "mesh_b")
    dtype = jnp.result_type(verts_a.dtype, verts_b.dtype)
    verts_a = verts_a.astype(dtype)
    verts_b = verts_b.astype(dtype)

    tris_b = verts_b[faces_b_i32]
    res_b_on_a = triangle_sdf_contact(
        sdf_a, tris_b[:, 0], tris_b[:, 1], tris_b[:, 2], policy=policy
    )

    tris_a = verts_a[faces_a_i32]
    res_a_on_b = triangle_sdf_contact(
        sdf_b, tris_a[:, 0], tris_a[:, 1], tris_a[:, 2], policy=policy
    )

    # Align pass 2 into pass 1's A -> B frame: witness on B, surface on A.
    cand_witness = jnp.concatenate(
        (res_b_on_a.witness_point, res_a_on_b.surface_point), axis=0
    )
    cand_surface = jnp.concatenate(
        (res_b_on_a.surface_point, res_a_on_b.witness_point), axis=0
    )
    cand_normal = jnp.concatenate((res_b_on_a.normal, -res_a_on_b.normal), axis=0)
    cand_dist = jnp.concatenate(
        (res_b_on_a.signed_distance, res_a_on_b.signed_distance), axis=0
    )
    cand_active = jnp.concatenate((res_b_on_a.active, res_a_on_b.active), axis=0)
    cand_medial = jnp.concatenate(
        (res_b_on_a.medial_axis_fallback, res_a_on_b.medial_axis_fallback), axis=0
    )
    cand_bary = jnp.concatenate((res_b_on_a.barycentric, res_a_on_b.barycentric), axis=0)

    (
        red_witness,
        red_surface,
        red_normal,
        red_dist,
        red_active,
        red_medial,
        red_bary,
        cluster_overflow,
    ) = _normal_clustered_reduction(
        cand_witness,
        cand_surface,
        cand_normal,
        cand_dist,
        cand_active,
        cand_medial,
        cand_bary,
        policy,
    )

    raw_a, _ = _unwrap_target(sdf_a)
    raw_b, _ = _unwrap_target(sdf_b)
    q_bound = max(raw_a.quantization_error_bound, raw_b.quantization_error_bound)
    finite = (
        jnp.isfinite(red_dist)
        & jnp.all(jnp.isfinite(red_witness), axis=-1)
        & jnp.all(jnp.isfinite(red_normal), axis=-1)
    )
    culled = ~red_active
    overflow_mask = jnp.broadcast_to(cluster_overflow, red_active.shape)
    reason_bits = (
        reason_bits_where(finite | (~red_active), AdmissibilityReason.NONFINITE)
        | reason_bits_where(~red_medial, SDFNarrowphaseReason.MEDIAL_AXIS_FALLBACK)
        | reason_bits_where(~overflow_mask, SDFNarrowphaseReason.CLUSTER_OVERFLOW)
    )
    margin = jnp.where(
        finite | (~red_active),
        jnp.where(
            red_medial | overflow_mask,
            jnp.asarray(-1.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
        ),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reason_bits,
        f"sdf-narrowphase.mesh:{raw_a.sdf_id}:{raw_b.sdf_id}",
        policy.policy_id,
    )
    return SDFContactWitnessResult(
        witness_point=red_witness,
        surface_point=red_surface,
        normal=red_normal,
        signed_distance=red_dist,
        active=red_active & finite,
        culled=culled,
        medial_axis_fallback=red_medial,
        cluster_overflow=cluster_overflow,
        barycentric=red_bary,
        quantization_error_bound=jnp.asarray(q_bound, dtype=dtype),
        admissibility=admissibility,
    )


__all__ = [
    "ContactBatchDims",
    "SDFContactWitnessResult",
    "SDFNarrowphasePolicy",
    "SDFNarrowphaseReason",
    "SDFTarget",
    "SDF_GOLDEN_SECTION_SWITCH",
    "SDF_MEDIAL_AXIS_SWITCH",
    "SDF_PGD_ACCEPT_SWITCH",
    "SDF_SPHERICAL_CULL_SWITCH",
    "SubgridSDFContactGeometry",
    "mesh_sdf_contact",
    "segment_sdf_contact",
    "tetrahedron_sdf_contact",
    "triangle_sdf_contact",
    "vertex_sdf_contact",
]
