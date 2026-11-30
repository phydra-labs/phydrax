#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Continuous-support multi-point vessel confinement geometry and witness plans."""

from __future__ import annotations

import math
from enum import IntFlag
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    DOMAIN_REASON_SHIFT,
    reason_bits_where,
    safe_norm,
    switch_where,
)
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier
from ...geometry._capabilities import GeometryCapability
from ...geometry._contracts import ClosestPointResult, CompiledGeometry
from ...geometry._surface_discretization import PreparedSurfaceDiscretization
from ...geometry.analytic._microrobot_shapes import _VesselLumenKernel
from ...typing import checked, Identifier
from ..particle._rigid_body import quaternion_rotation_matrix
from ._distance import contact_tangent_basis, ContactWitnessSlot
from ._guarantee import ContactGuaranteeLevel
from ._implicit_geometry import AbstractImplicitContactGeometry
from ._kinematics import ContactKinematicsBatch
from ._stencils import ContactStencilKind
from ._surface import CollisionFeatureKind, CollisionFeaturePolicy


_HIGHEST = jax.lax.Precision.HIGHEST


class ConfinementWitnessReason(IntFlag):
    """Domain admissibility reason bits for confinement witness evaluations."""

    NONE = 0
    PENETRATION = 1 << (DOMAIN_REASON_SHIFT + 0)
    INVALID_WITNESS = 1 << (DOMAIN_REASON_SHIFT + 1)


def _validate_nonnegative_real(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _validate_single_analytic_policy(
    feature_policy: CollisionFeaturePolicy, /
) -> CollisionFeaturePolicy:
    if (
        feature_policy.vertex_count != 0
        or feature_policy.edge_count != 0
        or feature_policy.face_count != 0
        or feature_policy.analytic_count != 1
    ):
        raise ValueError(
            "VesselConfinementGeometry requires exactly one analytic feature "
            "and zero mesh features."
        )
    return feature_policy


def _default_vessel_feature_policy(source_id: str, /) -> CollisionFeaturePolicy:
    return CollisionFeaturePolicy(
        np.asarray((0,), dtype=np.int64),
        np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        patch_ids=0,
        static_mask=True,
        provenance_id=f"vessel-confinement:{source_id}",
    )


def _normalize_query_points(points: ArrayLike, /) -> tuple[Array, jnp.dtype]:
    raw = jnp.asarray(points)
    if not jnp.issubdtype(raw.dtype, jnp.floating):
        raw = raw.astype(jnp.float64)
    if raw.ndim < 1 or raw.shape[-1] != 3:
        raise ValueError("Vessel confinement query points must have trailing shape (3,).")
    return raw, raw.dtype


def _normalize_vec3(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    if array.shape == (1, 3):
        return array[0]
    if array.shape == (3,):
        return array
    raise ValueError(f"{name} must have shape (3,) or (1, 3); got {array.shape}.")


def _normalize_quat4(value: ArrayLike, dtype: jnp.dtype, /) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(dtype)
    else:
        array = array.astype(dtype)
    if array.shape == (1, 4):
        return array[0]
    if array.shape == (4,):
        return array
    raise ValueError(
        f"body_orientation must have shape (4,) or (1, 4); got {array.shape}."
    )


def _build_group_candidate_tables(
    discretization: PreparedSurfaceDiscretization, /
) -> tuple[Array, Array, int]:
    groups = discretization.contact_groups
    if not groups:
        raise ValueError("discretization.contact_groups must be nonempty.")
    candidates_host = np.asarray(discretization.convex_hull_candidates, dtype=np.int32)
    if candidates_host.ndim != 1 or candidates_host.size == 0:
        raise ValueError("discretization.convex_hull_candidates must be nonempty.")
    candidate_positions = {
        int(node_index): pos for pos, node_index in enumerate(candidates_host)
    }
    group_count = len(groups)
    max_width = max(len(group) for group in groups)
    if max_width == 0:
        raise ValueError("Every contact group must contain at least one hull candidate.")
    indices = np.zeros((group_count, max_width), dtype=np.int32)
    mask = np.zeros((group_count, max_width), dtype=np.bool_)
    for g, members in enumerate(groups):
        if not members:
            raise ValueError(f"Contact group {g} is empty.")
        for slot, node_index in enumerate(members):
            pos = candidate_positions.get(int(node_index))
            if pos is None:
                raise ValueError(
                    f"Contact group {g} member {node_index} is absent from "
                    "convex_hull_candidates."
                )
            indices[g, slot] = pos
            mask[g, slot] = True
    return (
        jnp.asarray(indices, dtype=jnp.int32),
        jnp.asarray(mask, dtype=jnp.bool_),
        group_count,
    )


def _select_deepest_samples(
    cand_world: Array,
    cand_cp: ClosestPointResult,
    group_indices: Array,
    group_mask: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Select minimum-clearance hull sample witness per contact group."""
    cand_clearance = (-cand_cp.normal_coordinate).astype(dtype)
    cand_wall = cand_cp.closest_point.astype(dtype)
    cand_n_out = cand_cp.oriented_normal.astype(dtype)
    cand_valid = (
        jnp.isfinite(cand_clearance)
        & jnp.all(jnp.isfinite(cand_wall), axis=-1)
        & jnp.all(jnp.isfinite(cand_n_out), axis=-1)
        & cand_cp.normal_coordinate_valid
    )

    group_clearance = cand_clearance[group_indices]
    group_valid = group_mask & cand_valid[group_indices]
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    masked_clearance = jnp.where(group_valid, group_clearance, inf)
    best_slot = jnp.argmin(masked_clearance, axis=-1)
    row_indices = jnp.arange(group_indices.shape[0], dtype=jnp.int32)
    best_cand = group_indices[row_indices, best_slot]
    any_valid = jnp.any(group_valid, axis=-1)

    return (
        cand_world[best_cand],
        cand_wall[best_cand],
        cand_n_out[best_cand],
        cand_clearance[best_cand],
        any_valid & cand_valid[best_cand],
    )


def _query_support_iterate(
    live_geometry: CompiledGeometry,
    vessel: VesselConfinementGeometry,
    body_position: Array,
    rotation: Array,
    n_out_world: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate one continuous support witness pass in body -> world -> vessel."""
    directions_body = contract(
        "ji,gj->gi",
        rotation,
        n_out_world,
        use_blas=False,
        precision=_HIGHEST,
    )
    support_body = live_geometry.support_map(directions_body).astype(dtype)
    support_world = body_position[None, :] + contract(
        "ij,gj->gi",
        rotation,
        support_body,
        use_blas=False,
        precision=_HIGHEST,
    )
    cp = vessel.wall_closest_point(support_world)
    clearance = (-cp.normal_coordinate).astype(dtype)
    wall_points = cp.closest_point.astype(dtype)
    n_out = cp.oriented_normal.astype(dtype)
    valid = (
        jnp.all(jnp.isfinite(support_world), axis=-1)
        & jnp.isfinite(clearance)
        & jnp.all(jnp.isfinite(wall_points), axis=-1)
        & jnp.all(jnp.isfinite(n_out), axis=-1)
        & cp.normal_coordinate_valid
    )
    return support_world, wall_points, n_out, clearance, valid


def _select_partitioned_support_witnesses(
    group_centroids: Array,
    sample_world: Array,
    sample_wall: Array,
    sample_n_out: Array,
    sample_clearance: Array,
    sample_valid: Array,
    sup_world: Array,
    sup_wall: Array,
    sup_nout: Array,
    sup_cl: Array,
    sup_ok: Array,
    rounding_tol: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Assign continuous support witnesses within each group's spatial partition."""
    sup_sg = jax.lax.stop_gradient(sup_world)
    cent_sg = jax.lax.stop_gradient(group_centroids)
    diff_gk = sup_sg[:, None, :] - cent_sg[None, :, :]
    dist2_gk = jnp.sum(diff_gk * diff_gk, axis=-1)
    owner_group = jnp.argmin(dist2_gk, axis=-1)
    row_ids = jnp.arange(sample_valid.shape[0], dtype=owner_group.dtype)
    local_sup_ok = sup_ok & (owner_group == row_ids)

    sample_deeper = (
        sample_valid & local_sup_ok & (sample_clearance < sup_cl - rounding_tol)
    )
    use_support = local_sup_ok & (
        (~sample_valid) | (sup_cl <= sample_clearance + rounding_tol)
    )

    witness_world = switch_where(
        "discretization.contact.confinement_support_vs_sample",
        use_support[:, None],
        sup_world,
        sample_world,
        indicator=sample_clearance - sup_cl,
        resolution=rounding_tol,
    )
    wall_points = jnp.where(use_support[:, None], sup_wall, sample_wall)
    n_out = jnp.where(use_support[:, None], sup_nout, sample_n_out)
    clearance = jnp.where(use_support, sup_cl, sample_clearance)
    valid = jnp.where(use_support, local_sup_ok, sample_valid)

    # Guarantee the globally deepest continuous support witness is always placed
    # in its own owning spatial partition without overwriting other groups.
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    any_sup = jnp.any(sup_ok)
    best_g = jnp.argmin(jnp.where(sup_ok, sup_cl, inf))
    best_owner = owner_group[best_g]
    promote_global = (
        any_sup
        & (row_ids == best_owner)
        & ((~valid) | (sup_cl[best_g] <= clearance + rounding_tol))
    )
    witness_world = switch_where(
        "discretization.contact.confinement_global_support_owner",
        promote_global[:, None],
        jnp.broadcast_to(sup_world[best_g][None, :], witness_world.shape),
        witness_world,
        indicator=clearance - sup_cl[best_g],
        resolution=rounding_tol,
    )
    wall_points = jnp.where(
        promote_global[:, None], sup_wall[best_g][None, :], wall_points
    )
    n_out = jnp.where(promote_global[:, None], sup_nout[best_g][None, :], n_out)
    clearance = jnp.where(promote_global, sup_cl[best_g], clearance)
    valid = jnp.where(promote_global, sup_ok[best_g], valid)

    support_short = jnp.any(valid & sample_deeper)
    return witness_world, wall_points, n_out, clearance, valid, support_short


def _refine_support_witnesses(
    live_geometry: CompiledGeometry,
    vessel: VesselConfinementGeometry,
    body_position: Array,
    rotation: Array,
    group_centroids: Array,
    sample_world: Array,
    sample_wall: Array,
    sample_n_out: Array,
    sample_clearance: Array,
    sample_valid: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Refine discrete hull witnesses with partition-preserving continuous support."""
    pos_sg = jax.lax.stop_gradient(body_position)
    rot_sg = jax.lax.stop_gradient(rotation)
    n_init_sg = jax.lax.stop_gradient(sample_n_out)
    init_world_sg = jax.lax.stop_gradient(sample_world)
    init_wall_sg = jax.lax.stop_gradient(sample_wall)
    init_cl_sg = jax.lax.stop_gradient(sample_clearance)
    init_ok = jnp.zeros(sample_valid.shape, dtype=jnp.bool_)

    type _RefineState = tuple[Array, Array, Array, Array, Array, Array]

    def fixed_point_step(_idx: int, state: _RefineState) -> _RefineState:
        nout_curr, best_w, best_wall, best_n, best_cl, best_ok = state
        w_i, wall_i, n_i, cl_i, ok_i = _query_support_iterate(
            live_geometry, vessel, pos_sg, rot_sg, nout_curr, dtype
        )
        better = ok_i & ((~best_ok) | (cl_i < best_cl))
        next_w = jnp.where(better[:, None], w_i, best_w)
        next_wall = jnp.where(better[:, None], wall_i, best_wall)
        next_n = jnp.where(better[:, None], n_i, best_n)
        next_cl = jnp.where(better, cl_i, best_cl)
        next_ok = best_ok | ok_i
        next_nout = jnp.where(ok_i[:, None], n_i, nout_curr)
        return next_nout, next_w, next_wall, next_n, next_cl, next_ok

    (
        conv_nout,
        best_w_sg,
        best_wall_sg,
        best_n_sg,
        best_cl_sg,
        best_ok_sg,
    ) = jax.lax.fori_loop(
        0,
        8,
        fixed_point_step,
        (n_init_sg, init_world_sg, init_wall_sg, n_init_sg, init_cl_sg, init_ok),
    )

    # Final flowing-gradient support evaluation at the converged wall normal.
    s_world, s_wall, s_nout, s_cl, s_ok = _query_support_iterate(
        live_geometry,
        vessel,
        body_position,
        rotation,
        jax.lax.stop_gradient(conv_nout),
        dtype,
    )

    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    scale = jnp.maximum(
        jnp.maximum(safe_norm(sample_world, axis=-1), safe_norm(s_world, axis=-1)),
        jnp.asarray(1.0, dtype=dtype),
    )
    rounding_tol = jnp.asarray(128.0, dtype=dtype) * eps * scale

    prefer_final = s_ok & ((~best_ok_sg) | (s_cl <= best_cl_sg + rounding_tol))
    sup_world = switch_where(
        "discretization.contact.confinement_support_iterate",
        prefer_final[:, None],
        s_world,
        best_w_sg,
        indicator=best_cl_sg - s_cl,
    )
    sup_wall = jnp.where(prefer_final[:, None], s_wall, best_wall_sg)
    sup_nout = jnp.where(prefer_final[:, None], s_nout, best_n_sg)
    sup_cl = jnp.where(prefer_final, s_cl, best_cl_sg)
    sup_ok = s_ok | best_ok_sg

    return _select_partitioned_support_witnesses(
        group_centroids,
        sample_world,
        sample_wall,
        sample_n_out,
        sample_clearance,
        sample_valid,
        sup_world,
        sup_wall,
        sup_nout,
        sup_cl,
        sup_ok,
        rounding_tol,
        dtype,
    )


@final
class VesselConfinementGeometry(AbstractImplicitContactGeometry):
    """Analytic vessel-wall confinement boundary wrapping a compiled ``VesselLumen``.

    Follows Phydrax's contact sign convention where the free fluid lumen has
    positive signed distance (``clearance = -lumen_sdf > 0``) and ``normal``
    points inward from the vessel wall back into the fluid lumen
    (``wall_inward_normal = -lumen_boundary_normal``).
    """

    vessel: CompiledGeometry
    _feature_policy: CollisionFeaturePolicy
    _geometry_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        vessel: CompiledGeometry,
        /,
        *,
        feature_policy: CollisionFeaturePolicy | None = None,
        geometry_id: str | None = None,
    ) -> None:
        if not isinstance(vessel.kernel, _VesselLumenKernel):
            raise TypeError(
                "VesselConfinementGeometry requires a compiled VesselLumen geometry."
            )
        if vessel.ambient_dimension != 3:
            raise ValueError("VesselConfinementGeometry requires a 3-D VesselLumen.")
        for capability in (
            GeometryCapability.SIGNED_DISTANCE,
            GeometryCapability.CLOSEST_POINT,
            GeometryCapability.BOUNDARY_NORMAL,
            GeometryCapability.CONTACT_CURVATURE,
        ):
            vessel.require(capability)
        features = (
            _default_vessel_feature_policy(vessel.kernel.source_id)
            if feature_policy is None
            else _validate_single_analytic_policy(feature_policy)
        )
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "vessel-confinement-geometry",
                    "lumen_kind": vessel.kernel.lumen_kind,
                    "source_id": vessel.kernel.source_id,
                    "schema_id": vessel.schema.schema_id,
                    "feature_policy": features.policy_id,
                }
            )
            if geometry_id is None
            else canonical_identifier(geometry_id, "geometry_id")
        )
        self.vessel = vessel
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
        return ContactGuaranteeLevel.ANALYTIC_CONSERVATIVE

    def clearance(self, points: ArrayLike, /) -> Array:
        """Signed clearance inside the fluid lumen (positive inside fluid)."""
        points_, dtype = _normalize_query_points(points)
        return (-self.vessel.signed_distance(points_)).astype(dtype)

    def wall_outward_normal(self, points: ArrayLike, /) -> Array:
        """Unit normal pointing outward from the fluid lumen into the vessel wall."""
        points_, dtype = _normalize_query_points(points)
        return self.vessel.boundary_normal(points_).astype(dtype)

    def wall_inward_normal(self, points: ArrayLike, /) -> Array:
        """Unit normal pointing inward from the vessel wall into the fluid lumen."""
        return -self.wall_outward_normal(points)

    def wall_closest_point(self, points: ArrayLike, /) -> ClosestPointResult:
        """Single-pass vessel wall closest-point evaluation."""
        points_, _ = _normalize_query_points(points)
        return self.vessel.closest_point(points_)

    def principal_curvatures(self, points: ArrayLike, /) -> Array:
        """Ascending principal wall curvatures ``(..., 2)`` at query points."""
        points_, dtype = _normalize_query_points(points)
        leading = points_.shape[:-1]
        flat = points_.reshape((-1, 3))
        result = self.vessel.contact_curvature(flat)
        return result.principal_curvatures.astype(dtype).reshape((*leading, 2))

    def signed_distance(self, points: ArrayLike, /) -> Array:
        """Implicit contact signed distance (positive inside free lumen)."""
        return self.clearance(points)

    def normal(self, points: ArrayLike, /) -> Array:
        """Implicit contact normal pointing from wall into free fluid lumen."""
        return self.wall_inward_normal(points)

    def bounds(self, /) -> tuple[Array, Array]:
        box = self.vessel.bounds
        return box[0], box[1]


@final
class ConfinementWitnessEvaluation(StrictModule):
    """Multi-group continuous-support confinement witness evaluation."""

    witness_points_world: Array
    witness_arms_world: Array
    wall_points_world: Array
    inward_normals: Array
    gaps: Array
    valid: Array
    held_by_samples: Array
    support_short: Array
    touching: Array
    min_gap_m: Array
    admissibility: AdmissibilityHeader


def _build_witness_admissibility(
    pos: Array,
    quat: Array,
    witness_world: Array,
    wall_points: Array,
    inward_normals: Array,
    gaps: Array,
    valid: Array,
    min_gap: Array,
    plan_id: str,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, AdmissibilityHeader]:
    """Assemble pose/witness finiteness and penetration admissibility header."""
    pose_finite = (
        jnp.all(jnp.isfinite(pos))
        & jnp.all(jnp.isfinite(quat))
        & (jnp.sum(quat * quat) > jnp.asarray(0.0, dtype=dtype))
    )
    arrays_finite = (
        pose_finite
        & jnp.all(jnp.isfinite(witness_world))
        & jnp.all(jnp.isfinite(wall_points))
        & jnp.all(jnp.isfinite(inward_normals))
        & jnp.all(jnp.isfinite(gaps))
        & jnp.isfinite(min_gap)
    )
    all_valid = jnp.all(valid) & pose_finite
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    scale = jnp.maximum(
        jnp.max(safe_norm(witness_world, axis=-1)),
        jnp.asarray(1.0, dtype=dtype),
    )
    rounding_tol = jnp.asarray(64.0, dtype=dtype) * eps * scale
    no_penetration = min_gap >= -rounding_tol
    reasons = (
        reason_bits_where(arrays_finite, AdmissibilityReason.NONFINITE)
        | reason_bits_where(no_penetration, ConfinementWitnessReason.PENETRATION)
        | reason_bits_where(all_valid, ConfinementWitnessReason.INVALID_WITNESS)
    )
    admissible_margin = jnp.where(
        arrays_finite,
        jnp.where(
            no_penetration,
            jnp.maximum(min_gap, jnp.asarray(0.0, dtype=dtype)),
            min_gap,
        ),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "confinement-witness-admissibility",
            "plan_id": plan_id,
        }
    )
    return pose_finite, AdmissibilityHeader(
        admissible_margin,
        reasons,
        plan_id,
        evidence_id,
    )


def _compute_group_centroids(
    cand_world: Array,
    group_indices: Array,
    group_mask: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Compute world-frame spatial centroid for each contact group partition."""
    group_pts = cand_world[group_indices]
    mask_f = group_mask.astype(dtype)[..., None]
    counts = jnp.maximum(jnp.sum(mask_f, axis=1), jnp.asarray(1.0, dtype=dtype))
    return jnp.sum(group_pts * mask_f, axis=1) / counts


@final
class ContinuousSupportConfinementWitnessPlan(StrictModule, NonTrainableState):
    """Convex-hull-pruned, continuous-support vessel confinement witness plan."""

    __strict_contract__ = True

    body_geometry: CompiledGeometry
    discretization: PreparedSurfaceDiscretization
    vessel: VesselConfinementGeometry
    group_candidate_indices: Array
    group_candidate_mask: Array
    margin_m: float = eqx.field(static=True)
    activation_distance_m: float = eqx.field(static=True)
    group_count: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        body_geometry: CompiledGeometry,
        discretization: PreparedSurfaceDiscretization,
        vessel: VesselConfinementGeometry,
        margin_m: float = 0.0,
        activation_distance_m: float = 1.0e-6,
        plan_id: str | None = None,
    ) -> None:
        if body_geometry.ambient_dimension != 3:
            raise ValueError(
                "ContinuousSupportConfinementWitnessPlan requires a 3-D body geometry."
            )
        body_geometry.require(GeometryCapability.BOUNDARY_ATLAS)
        margin_ = _validate_nonnegative_real(margin_m, "margin_m")
        activation_ = _validate_nonnegative_real(
            activation_distance_m, "activation_distance_m"
        )
        group_indices, group_mask, group_count = _build_group_candidate_tables(
            discretization
        )
        generated = canonical_fingerprint(
            {
                "kind": "continuous-support-confinement-witness-plan",
                "discretization": discretization.prepared_id,
                "vessel": vessel.geometry_id,
                "margin_m": margin_,
                "activation_distance_m": activation_,
                "group_count": group_count,
            }
        )
        self.body_geometry = body_geometry
        self.discretization = discretization
        self.vessel = vessel
        self.group_candidate_indices = group_indices
        self.group_candidate_mask = group_mask
        self.margin_m = margin_
        self.activation_distance_m = activation_
        self.group_count = group_count
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @checked
    def evaluate(
        self,
        body_position: ArrayLike,
        body_orientation: ArrayLike,
        /,
        *,
        body_geometry: CompiledGeometry | None = None,
    ) -> ConfinementWitnessEvaluation:
        """Evaluate deepest confinement witnesses per contact group in pure JAX."""
        live_geometry = self.body_geometry if body_geometry is None else body_geometry
        if live_geometry.ambient_dimension != 3:
            raise ValueError("Live body geometry must be 3-D.")
        live_geometry.require(GeometryCapability.BOUNDARY_ATLAS)

        pos = _normalize_vec3(body_position, "body_position")
        dtype = pos.dtype
        quat = _normalize_quat4(body_orientation, dtype)
        rotation = quaternion_rotation_matrix(quat).astype(dtype)

        surface = self.discretization.evaluate(live_geometry)
        cand_body = surface.force_points[
            self.discretization.convex_hull_candidates
        ].astype(dtype)
        cand_world = pos[None, :] + contract(
            "ij,hj->hi",
            rotation,
            cand_body,
            use_blas=False,
            precision=_HIGHEST,
        )
        cand_cp = self.vessel.wall_closest_point(cand_world)

        (
            sample_world,
            sample_wall,
            sample_n_out,
            sample_clearance,
            sample_valid,
        ) = _select_deepest_samples(
            cand_world,
            cand_cp,
            self.group_candidate_indices,
            self.group_candidate_mask,
            dtype,
        )

        if live_geometry.has_capability(GeometryCapability.SUPPORT_MAP):
            group_centroids = _compute_group_centroids(
                cand_world,
                self.group_candidate_indices,
                self.group_candidate_mask,
                dtype,
            )
            (
                witness_world,
                wall_points,
                n_out,
                clearance,
                valid,
                support_short,
            ) = _refine_support_witnesses(
                live_geometry,
                self.vessel,
                pos,
                rotation,
                group_centroids,
                sample_world,
                sample_wall,
                sample_n_out,
                sample_clearance,
                sample_valid,
                dtype,
            )
            held_by_samples = jnp.asarray(False, dtype=jnp.bool_)
        else:
            witness_world = sample_world
            wall_points = sample_wall
            n_out = sample_n_out
            clearance = sample_clearance
            valid = sample_valid
            held_by_samples = jnp.asarray(True, dtype=jnp.bool_)
            support_short = jnp.asarray(False, dtype=jnp.bool_)

        arms = witness_world - pos[None, :]
        inward_normals = -n_out
        margin_arr = jnp.asarray(self.margin_m, dtype=dtype)
        activation_arr = jnp.asarray(self.activation_distance_m, dtype=dtype)
        gaps = clearance - margin_arr

        inf = jnp.asarray(jnp.inf, dtype=dtype)
        min_gap = jnp.min(jnp.where(valid, gaps, inf))
        touching = jnp.any(valid & (gaps <= activation_arr))
        pose_finite, admissibility = _build_witness_admissibility(
            pos,
            quat,
            witness_world,
            wall_points,
            inward_normals,
            gaps,
            valid,
            min_gap,
            self.plan_id,
            dtype,
        )
        return ConfinementWitnessEvaluation(
            witness_points_world=witness_world,
            witness_arms_world=arms,
            wall_points_world=wall_points,
            inward_normals=inward_normals,
            gaps=gaps,
            valid=valid & pose_finite,
            held_by_samples=held_by_samples,
            support_short=support_short,
            touching=touching & pose_finite,
            min_gap_m=min_gap,
            admissibility=admissibility,
        )

    @checked
    def to_contact_kinematics_batch(
        self,
        evaluation: ConfinementWitnessEvaluation,
        body_velocity: ArrayLike,
        body_angular_velocity: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> ContactKinematicsBatch:
        """Bridge confinement witnesses to Phydrax's ``ContactKinematicsBatch``."""
        dtype = evaluation.gaps.dtype
        count = self.group_count
        if evaluation.gaps.shape != (count,):
            raise ValueError(
                f"evaluation group count {evaluation.gaps.shape} does not match "
                f"plan group_count ({count},)."
            )
        vel = _normalize_vec3(body_velocity, "body_velocity").astype(dtype)
        omega = _normalize_vec3(body_angular_velocity, "body_angular_velocity").astype(
            dtype
        )
        dt_raw = jnp.asarray(step_size)
        if dt_raw.shape != ():
            raise ValueError("step_size must be scalar.")
        dt = dt_raw.astype(dtype)

        arms = evaluation.witness_arms_world
        omega_b = jnp.broadcast_to(omega[None, :], arms.shape)
        vel_b = jnp.broadcast_to(vel[None, :], arms.shape)
        point_vel = vel_b + jnp.cross(omega_b, arms)

        normal = evaluation.inward_normals
        tangent = contact_tangent_basis(normal)
        normal_velocity = jnp.sum(point_vel * normal, axis=-1)
        tangential_velocity = contract(
            "gij,gi->gj",
            tangent,
            point_vel,
            use_blas=False,
            precision=_HIGHEST,
        )
        tangential_slip = dt * tangential_velocity

        margin_vec = jnp.full((count,), self.margin_m, dtype=dtype)
        distance = evaluation.gaps + margin_vec
        zero = jnp.asarray(0.0, dtype=dtype)
        step_valid = jnp.isfinite(dt) & (dt > zero)
        finite_per_route = (
            jnp.isfinite(distance)
            & jnp.isfinite(evaluation.gaps)
            & jnp.isfinite(normal_velocity)
            & jnp.all(jnp.isfinite(tangential_velocity), axis=-1)
            & jnp.all(jnp.isfinite(tangential_slip), axis=-1)
            & jnp.all(jnp.isfinite(normal), axis=-1)
            & jnp.all(jnp.isfinite(tangent), axis=(-2, -1))
        )
        failed = (~evaluation.valid) | (~finite_per_route)
        valid = evaluation.valid & finite_per_route & step_valid

        idx_32 = jnp.arange(count, dtype=jnp.int32)
        idx_64 = jnp.arange(count, dtype=jnp.int64)
        zeros_32 = jnp.zeros((count,), dtype=jnp.int32)
        zeros_64 = jnp.zeros((count,), dtype=jnp.int64)
        policy = self.vessel.feature_policy
        right_feature_id = jnp.broadcast_to(policy.feature_ids[0], (count,))
        right_participant = jnp.broadcast_to(policy.participant_ids[0], (count,))
        right_body = jnp.broadcast_to(policy.body_ids[0], (count,))
        right_material = jnp.broadcast_to(policy.material_ids[0], (count,))
        right_patch = jnp.broadcast_to(policy.patch_ids[0], (count,))

        batch_id = canonical_fingerprint(
            {
                "kind": "confinement-contact-kinematics-batch",
                "plan_id": self.plan_id,
                "group_count": count,
            }
        )
        return ContactKinematicsBatch(
            vertex_indices=idx_32[:, None],
            left_feature_ids=idx_64,
            right_feature_ids=right_feature_id,
            left_feature_indices=idx_32,
            right_feature_indices=zeros_32,
            route_keys=idx_64,
            witness_slots=jnp.full(
                (count,), int(ContactWitnessSlot.FIRST), dtype=jnp.int32
            ),
            left_participant_ids=zeros_64,
            right_participant_ids=right_participant,
            left_body_ids=zeros_64,
            right_body_ids=right_body,
            left_material_ids=zeros_64,
            right_material_ids=right_material,
            left_patch_ids=idx_64,
            right_patch_ids=right_patch,
            coefficients=jnp.ones((count, 1), dtype=dtype),
            left_witness=evaluation.witness_points_world,
            right_witness=evaluation.wall_points_world,
            normal=normal,
            tangent_basis=tangent,
            distance=distance,
            gap=evaluation.gaps,
            normal_velocity=normal_velocity,
            tangential_velocity=tangential_velocity,
            tangential_slip_increment=tangential_slip,
            quadrature_weight=jnp.ones((count,), dtype=dtype),
            minimum_separation=margin_vec,
            feature=zeros_32,
            feature_margin=jnp.abs(evaluation.gaps),
            failed=failed,
            valid=valid,
            finite=step_valid & ~jnp.any(failed),
            kind=ContactStencilKind.VERTEX_PLANE,
            catalogue_id=self.vessel.geometry_id,
            batch_id=batch_id,
        )


__all__ = [
    "ConfinementWitnessEvaluation",
    "ConfinementWitnessReason",
    "ContinuousSupportConfinementWitnessPlan",
    "VesselConfinementGeometry",
]
