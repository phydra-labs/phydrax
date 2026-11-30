#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Signed-distance reinitialization, C1/C2 boundary-patch blending, and trust gating."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, finite_real_scalar, positive_integer
from ...typing import checked, parse
from .._certificate import (
    DistanceSemantics,
    FieldCertificate,
    FieldRegularity,
    SignReliability,
    ZeroSetAccuracy,
)
from .._contracts import CompiledGeometry
from .._triangle_surface_distance import directed_distance_bounds
from ..simplicial import SegmentBVH, SignedDistanceSign, TriangleBVH, TriangleMesh
from ._adaptive_discovery import (
    AdaptiveImplicitSurface,
    discover_adaptive_implicit_surface,
)
from ._policy import AdaptiveImplicitSurfacePolicy, AdaptiveImplicitSurfaceStatus


type SDFReinitializationMethod = Literal["exact_surface", "russo_smereka_pde"]
type BoundaryPatchBlendProfile = Literal["cubic_smoothstep", "quintic_smoothstep"]

_EXACT_EIKONAL_SAMPLE_FACES = 128
_EXACT_EIKONAL_TOLERANCE = 1.0e-2
_ZERO_SET_RANK = {
    ZeroSetAccuracy.EXACT: 0,
    ZeroSetAccuracy.TOLERANCE_BOUND: 1,
    ZeroSetAccuracy.APPROXIMATE: 2,
}
_SIGN_RELIABILITY_RANK = {
    SignReliability.RELIABLE: 0,
    SignReliability.LOCAL: 1,
    SignReliability.UNRELIABLE: 2,
}


def _reinitialization_provenance_prefix(method: SDFReinitializationMethod, /) -> str:
    match method:
        case "exact_surface":
            return "reinitialize-sdf-exact"
        case "russo_smereka_pde":
            return "reinitialize-sdf-pde"
        case _:
            assert_never(method)


@final
class SDFReinitializationEvidence(StrictModule, NonTrainableState):
    """Diagnostics and honest field certificate for SDF reinitialization."""

    method: SDFReinitializationMethod = eqx.field(static=True)
    zero_set_drift_max: Array
    eikonal_residual_l2: Array
    eikonal_residual_max: Array
    iterations: Array
    certificate: FieldCertificate = eqx.field(static=True)
    accepted: Array
    evidence_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        method: SDFReinitializationMethod,
        zero_set_drift_max: ArrayLike,
        eikonal_residual_l2: ArrayLike,
        eikonal_residual_max: ArrayLike,
        iterations: ArrayLike,
        certificate: FieldCertificate,
        accepted: ArrayLike,
        evidence_id: str,
    ) -> None:
        method_ = parse(method, SDFReinitializationMethod, "method")
        evidence_id_ = canonical_identifier(evidence_id, "evidence_id")
        drift = jnp.asarray(zero_set_drift_max, dtype=jnp.float64)
        res_l2 = jnp.asarray(eikonal_residual_l2, dtype=jnp.float64)
        res_max = jnp.asarray(eikonal_residual_max, dtype=jnp.float64)
        iters = jnp.asarray(iterations, dtype=jnp.int32)
        acc = jnp.asarray(accepted, dtype=jnp.bool_)
        for name, value in (
            ("zero_set_drift_max", drift),
            ("eikonal_residual_l2", res_l2),
            ("eikonal_residual_max", res_max),
            ("iterations", iters),
            ("accepted", acc),
        ):
            if value.ndim != 0:
                raise ValueError(f"{name} must be a scalar.")
        self.method = method_
        self.zero_set_drift_max = drift
        self.eikonal_residual_l2 = res_l2
        self.eikonal_residual_max = res_max
        self.iterations = iters
        self.certificate = certificate
        self.accepted = acc
        self.evidence_id = evidence_id_


@final
class RussoSmerekaPolicy(StrictModule, NonTrainableState):
    """Static numerical policy for Russo-Smereka subcell PDE reinitialization."""

    steps: int = eqx.field(static=True)
    cfl: float = eqx.field(static=True)
    interface_tolerance: float = eqx.field(static=True)
    eikonal_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        steps: int = 20,
        cfl: float = 0.45,
        interface_tolerance: float = 1.0e-10,
        eikonal_tolerance: float = 5.0e-2,
    ) -> None:
        steps_ = positive_integer(steps, "steps")
        cfl_ = finite_real_scalar(cfl, "cfl")
        if not 0.0 < cfl_ <= 0.5:
            raise ValueError("cfl must be in (0, 0.5].")
        iface_tol = finite_real_scalar(interface_tolerance, "interface_tolerance")
        if iface_tol <= 0.0:
            raise ValueError("interface_tolerance must be positive.")
        eikonal_tol = finite_real_scalar(eikonal_tolerance, "eikonal_tolerance")
        if eikonal_tol <= 0.0:
            raise ValueError("eikonal_tolerance must be positive.")
        self.steps = steps_
        self.cfl = cfl_
        self.interface_tolerance = iface_tol
        self.eikonal_tolerance = eikonal_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "russo-smereka-policy",
                "steps": steps_,
                "cfl": cfl_,
                "interface_tolerance": iface_tol,
                "eikonal_tolerance": eikonal_tol,
            }
        )


def _surface_sample_eikonal_residuals(
    mesh: TriangleMesh,
    bvh: TriangleBVH,
    sign: SignedDistanceSign,
    /,
) -> tuple[float, float]:
    """Finite-difference Eikonal residual around sampled face centroids of `mesh`."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    face_count = faces.shape[0]
    if face_count <= _EXACT_EIKONAL_SAMPLE_FACES:
        indices = np.arange(face_count, dtype=np.int64)
    else:
        indices = np.linspace(
            0, face_count - 1, _EXACT_EIKONAL_SAMPLE_FACES, dtype=np.int64
        )
    triangles = vertices[faces[indices]]
    edge_ab = triangles[:, 1] - triangles[:, 0]
    edge_bc = triangles[:, 2] - triangles[:, 1]
    edge_ca = triangles[:, 0] - triangles[:, 2]
    cross = np.cross(edge_ab, triangles[:, 2] - triangles[:, 0])
    twice_area = np.linalg.norm(cross, axis=-1)
    normals = cross / twice_area[:, None]
    perimeter = (
        np.linalg.norm(edge_ab, axis=-1)
        + np.linalg.norm(edge_bc, axis=-1)
        + np.linalg.norm(edge_ca, axis=-1)
    )
    inradius = twice_area / perimeter
    bbox_diag = float(np.linalg.norm(np.max(vertices, axis=0) - np.min(vertices, axis=0)))
    min_step = 1.0e-7 * max(bbox_diag, float(np.finfo(np.float64).tiny))
    offset = np.maximum(0.05 * inradius, 10.0 * min_step)
    fd_step = np.maximum(0.005 * inradius, min_step)
    centroids = np.mean(triangles, axis=1)
    samples = np.concatenate(
        (centroids + offset[:, None] * normals, centroids - offset[:, None] * normals),
        axis=0,
    )
    steps = np.concatenate((fd_step, fd_step), axis=0)
    axes = np.eye(3, dtype=np.float64)
    deltas = np.concatenate((axes, -axes), axis=0)
    stencil = samples[:, None, :] + steps[:, None, None] * deltas[None, :, :]
    values = np.asarray(bvh.signed_distance(stencil, sign=sign), dtype=np.float64)
    grad = (values[:, :3] - values[:, 3:]) / (2.0 * steps[:, None])
    residual = np.linalg.norm(grad, axis=-1) - 1.0
    l2 = float(np.sqrt(np.mean(residual * residual)))
    max_abs = float(np.max(np.abs(residual)))
    return l2, max_abs


def _exact_reinit_certificate(
    surface: AdaptiveImplicitSurface,
    *,
    source_id: str,
    watertight: bool,
    accepted: bool,
) -> FieldCertificate:
    """Build an honest certificate for surface-BVH exact reinitialization."""
    match surface.evidence.accuracy:
        case "certified" | "enclosed":
            zero_set_accuracy = (
                ZeroSetAccuracy.TOLERANCE_BOUND
                if accepted
                else ZeroSetAccuracy.APPROXIMATE
            )
        case "sampled":
            zero_set_accuracy = ZeroSetAccuracy.APPROXIMATE
        case _:
            assert_never(surface.evidence.accuracy)
    sign_reliability = (
        SignReliability.RELIABLE if (watertight and accepted) else SignReliability.LOCAL
    )
    prefix = _reinitialization_provenance_prefix("exact_surface")
    return FieldCertificate(
        zero_set_accuracy=zero_set_accuracy,
        sign_reliability=sign_reliability,
        distance_semantics=DistanceSemantics.APPROXIMATE,
        regularity=FieldRegularity.PIECEWISE_SMOOTH,
        safe_step_factor=None,
        validity_region="declared_domain",
        parameter_differentiable=False,
        provenance=(f"{prefix}:{source_id}",),
    )


@checked
def reinitialize_sdf_exact(
    geometry: CompiledGeometry,
    query_points: ArrayLike,
    /,
    *,
    domain: ArrayLike,
    discovery_policy: AdaptiveImplicitSurfacePolicy | None = None,
    source_id: str,
    sign: SignedDistanceSign = "winding_number",
) -> tuple[Array, SDFReinitializationEvidence]:
    """Reinitialize an implicit field on arbitrary 3D query points via surface BVH.

    Discovers the zero set adaptively without allocating a dense Cartesian grid,
    builds a `TriangleBVH` over the extracted surface mesh, and evaluates signed
    distances directly at `query_points`.
    """
    if geometry.ambient_dimension != 3:
        raise ValueError(
            "Exact surface SDF reinitialization requires a 3D CompiledGeometry."
        )
    source_id_ = canonical_identifier(source_id, "source_id")
    sign_ = parse(sign, SignedDistanceSign, "sign")
    points = jnp.asarray(query_points, dtype=jnp.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("query_points must have trailing dimension 3.")
    points_host = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(points_host)):
        raise ValueError("query_points must contain only finite values.")

    policy_ = (
        AdaptiveImplicitSurfacePolicy() if discovery_policy is None else discovery_policy
    )
    surface = discover_adaptive_implicit_surface(
        geometry,
        domain=domain,
        policy=policy_,
        source_id=source_id_,
    )
    mesh = surface.mesh
    if mesh is None:
        raise ValueError(
            "Adaptive implicit surface discovery did not extract a mesh "
            f"(status={surface.evidence.status_flags!r})."
        )
    bvh = TriangleBVH(mesh)
    if points.size == 0:
        signed_distances = jnp.empty(points.shape[:-1], dtype=jnp.float64)
    else:
        signed_distances = bvh.signed_distance(points, sign=sign_)

    bvh_vertex_drift = float(
        np.max(
            np.abs(
                np.asarray(
                    bvh.signed_distance(mesh.vertices, sign=sign_), dtype=np.float64
                )
            )
        )
    )
    source_vertex_residual = float(
        np.max(
            np.abs(np.asarray(geometry.boundary_field(mesh.vertices), dtype=np.float64))
        )
    )
    zero_set_drift_max = max(bvh_vertex_drift, source_vertex_residual)
    eikonal_l2, eikonal_max = _surface_sample_eikonal_residuals(mesh, bvh, sign_)

    watertight = bool(mesh.topology.watertight)
    discovery_clean = surface.evidence.status == int(
        AdaptiveImplicitSurfaceStatus.SUCCESS
    )
    accepted_flag = (
        watertight
        and discovery_clean
        and math.isfinite(zero_set_drift_max)
        and math.isfinite(eikonal_l2)
        and math.isfinite(eikonal_max)
        and eikonal_max <= _EXACT_EIKONAL_TOLERANCE
    )
    certificate = _exact_reinit_certificate(
        surface,
        source_id=source_id_,
        watertight=watertight,
        accepted=accepted_flag,
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "sdf-reinitialization-evidence",
            "method": "exact_surface",
            "source_id": source_id_,
            "sign": sign_,
            "surface_evidence": surface.evidence.evidence_id,
            "watertight": watertight,
            "accepted": accepted_flag,
            "zero_set_drift_max": zero_set_drift_max,
            "eikonal_residual_l2": eikonal_l2,
            "eikonal_residual_max": eikonal_max,
        }
    )
    evidence = SDFReinitializationEvidence(
        method="exact_surface",
        zero_set_drift_max=jnp.asarray(zero_set_drift_max, dtype=jnp.float64),
        eikonal_residual_l2=jnp.asarray(eikonal_l2, dtype=jnp.float64),
        eikonal_residual_max=jnp.asarray(eikonal_max, dtype=jnp.float64),
        iterations=jnp.asarray(0, dtype=jnp.int32),
        certificate=certificate,
        accepted=jnp.asarray(accepted_flag, dtype=jnp.bool_),
        evidence_id=evidence_id,
    )
    return signed_distances, evidence


def _check_static_scalar_spacing(value: object, name: str, /) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be real scalars.")
    if isinstance(value, (int, float)) and (not math.isfinite(value) or value <= 0.0):
        raise ValueError(f"{name} must be finite and positive.")


def _check_static_spacing(spacing: object, ndim: int, /) -> None:
    """Validate Python scalar/sequence spacing without synchronizing JAX arrays."""
    if isinstance(spacing, bool):
        raise TypeError("spacing must be a real scalar or sequence of real scalars.")
    if isinstance(spacing, (int, float)):
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("spacing must be finite and positive.")
        return
    if not isinstance(spacing, (tuple, list)):
        return
    if len(spacing) != ndim:
        raise ValueError(f"spacing must have length {ndim} for a {ndim}D grid.")
    for entry in spacing:
        _check_static_scalar_spacing(entry, "spacing entries")


def _validate_pde_inputs(
    phi: ArrayLike,
    spacing: ArrayLike,
    active_mask: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Normalize and structurally validate 2D/3D PDE reinitialization inputs."""
    raw = jnp.asarray(phi)
    if jnp.issubdtype(raw.dtype, jnp.bool_) or jnp.issubdtype(
        raw.dtype, jnp.complexfloating
    ):
        raise TypeError("phi must have a real numeric dtype.")
    phi0 = raw if jnp.issubdtype(raw.dtype, jnp.floating) else raw.astype(jnp.float64)
    ndim = phi0.ndim
    if ndim not in (2, 3):
        raise ValueError("phi must be a 2D or 3D Cartesian grid.")
    if min(phi0.shape) < 3:
        raise ValueError("Each axis of phi must have at least 3 grid points.")

    _check_static_spacing(spacing, ndim)
    spacing_arr = jnp.asarray(spacing)
    if jnp.issubdtype(spacing_arr.dtype, jnp.bool_) or jnp.issubdtype(
        spacing_arr.dtype, jnp.complexfloating
    ):
        raise TypeError("spacing must have a real numeric dtype.")
    spacing_float = spacing_arr.astype(phi0.dtype)
    if spacing_float.ndim == 0:
        h = jnp.broadcast_to(spacing_float, (ndim,))
    elif spacing_float.ndim == 1 and spacing_float.shape[0] == ndim:
        h = spacing_float
    else:
        raise ValueError(f"spacing must be a scalar or length-{ndim} vector.")

    if active_mask is None:
        mask = jnp.ones(phi0.shape, dtype=jnp.bool_)
    else:
        mask = jnp.asarray(active_mask, dtype=jnp.bool_)
        if mask.shape != phi0.shape:
            raise ValueError(f"active_mask must have shape {phi0.shape}.")

    zero = jnp.asarray(0.0, dtype=phi0.dtype)
    spacing_valid = jnp.all(jnp.isfinite(h) & (h > zero))
    return phi0, h, mask, spacing_valid


def _shift_edge(field: Array, axis: int, direction: Literal[-1, 1], /) -> Array:
    """Shift `field` along `axis` with edge clamping."""
    pad = [(0, 0)] * field.ndim
    slices = [slice(None)] * field.ndim
    extent = field.shape[axis]
    if direction == -1:
        pad[axis] = (1, 0)
        slices[axis] = slice(0, extent)
    else:
        pad[axis] = (0, 1)
        slices[axis] = slice(1, extent + 1)
    return jnp.pad(field, pad, mode="edge")[tuple(slices)]


def _shift_mask(mask: Array, axis: int, direction: Literal[-1, 1], /) -> Array:
    """Shift boolean `mask` along `axis` with False padding outside the grid."""
    pad = [(0, 0)] * mask.ndim
    slices = [slice(None)] * mask.ndim
    extent = mask.shape[axis]
    if direction == -1:
        pad[axis] = (1, 0)
        slices[axis] = slice(0, extent)
    else:
        pad[axis] = (0, 1)
        slices[axis] = slice(1, extent + 1)
    return jnp.pad(mask, pad, mode="constant", constant_values=False)[tuple(slices)]


def _masked_neighbors(
    field: Array, mask: Array, axis: int, /
) -> tuple[Array, Array, Array, Array]:
    """Return `(minus_val, plus_val, minus_active, plus_active)` along `axis`."""
    minus_active = _shift_mask(mask, axis, -1)
    plus_active = _shift_mask(mask, axis, 1)
    minus_val = jnp.where(minus_active, _shift_edge(field, axis, -1), field)
    plus_val = jnp.where(plus_active, _shift_edge(field, axis, 1), field)
    return minus_val, plus_val, minus_active, plus_active


def _subcell_interface_data(
    phi0: Array,
    h: Array,
    mask: Array,
    tolerance: float,
    /,
) -> tuple[Array, Array, Array]:
    """Precompute sign, interface-cell mask, and Russo-Smereka subcell distance."""
    dtype = phi0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    eps = jnp.asarray(tolerance, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    sign0 = jnp.sign(phi0)
    is_interface = phi0 == zero
    grad_c_sq = jnp.zeros_like(phi0)
    max_one_sided = jnp.zeros_like(phi0)
    for axis in range(phi0.ndim):
        h_axis = h[axis]
        p_minus, p_plus, m_active, p_active = _masked_neighbors(phi0, mask, axis)
        cross_minus = m_active & ((phi0 * p_minus) <= zero)
        cross_plus = p_active & ((phi0 * p_plus) <= zero)
        is_interface = is_interface | cross_minus | cross_plus
        span = m_active.astype(dtype) + p_active.astype(dtype)
        dc = (p_plus - p_minus) / (jnp.maximum(span, one) * h_axis)
        dp = (p_plus - phi0) / h_axis
        dm = (phi0 - p_minus) / h_axis
        grad_c_sq = grad_c_sq + dc * dc
        max_one_sided = jnp.maximum(
            max_one_sided,
            jnp.maximum(jnp.abs(dp), jnp.abs(dm)),
        )
    grad_scale = jnp.maximum(jnp.sqrt(grad_c_sq), jnp.maximum(max_one_sided, eps))
    subcell_distance = phi0 / grad_scale
    return sign0, is_interface & mask, subcell_distance


def _godunov_gradient_norm(phi: Array, h: Array, mask: Array, sign0: Array, /) -> Array:
    """First-order Godunov upwind discretization of `||grad(phi)||_2`."""
    dtype = phi.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    pos_sq = jnp.zeros_like(phi)
    neg_sq = jnp.zeros_like(phi)
    for axis in range(phi.ndim):
        h_axis = h[axis]
        p_minus, p_plus, _, _ = _masked_neighbors(phi, mask, axis)
        dm = (phi - p_minus) / h_axis
        dp = (p_plus - phi) / h_axis
        dm_pos = jnp.maximum(dm, zero)
        dp_neg = jnp.minimum(dp, zero)
        dm_neg = jnp.minimum(dm, zero)
        dp_pos = jnp.maximum(dp, zero)
        pos_sq = pos_sq + jnp.maximum(dm_pos * dm_pos, dp_neg * dp_neg)
        neg_sq = neg_sq + jnp.maximum(dm_neg * dm_neg, dp_pos * dp_pos)
    return jnp.where(sign0 > zero, jnp.sqrt(pos_sq), jnp.sqrt(neg_sq))


def _interior_mask(shape: tuple[int, ...], /) -> Array:
    """Boolean mask selecting strictly interior cells of a 2D or 3D grid."""
    mask = jnp.ones(shape, dtype=jnp.bool_)
    for axis in range(len(shape)):
        first: list[int | slice] = [slice(None)] * len(shape)
        last: list[int | slice] = [slice(None)] * len(shape)
        first[axis] = 0
        last[axis] = -1
        mask = mask.at[tuple(first)].set(False)
        mask = mask.at[tuple(last)].set(False)
    return mask


def _pde_zero_set_drift(
    phi0: Array,
    phi: Array,
    h: Array,
    mask: Array,
    /,
) -> Array:
    """Maximum physical zero-crossing displacement on active interface cells/edges."""
    dtype = phi.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    exact_zero_drift = jnp.max(jnp.where(mask & (phi0 == zero), jnp.abs(phi), zero))
    max_drift = exact_zero_drift
    for axis in range(phi.ndim):
        h_axis = h[axis]
        p0_plus = _shift_edge(phi0, axis, 1)
        p_plus = _shift_edge(phi, axis, 1)
        both_active = mask & _shift_mask(mask, axis, 1)
        crossing = both_active & ((phi0 * p0_plus) < zero)
        abs_p0 = jnp.abs(phi0)
        abs_p0_plus = jnp.abs(p0_plus)
        abs_p = jnp.abs(phi)
        abs_p_plus = jnp.abs(p_plus)
        t0 = abs_p0 / jnp.maximum(abs_p0 + abs_p0_plus, tiny)
        t1 = abs_p / jnp.maximum(abs_p + abs_p_plus, tiny)
        sign_kept = ((phi * phi0) >= zero) & ((p_plus * p0_plus) >= zero)
        edge_shift = jnp.where(sign_kept, h_axis * jnp.abs(t1 - t0), h_axis)
        max_drift = jnp.maximum(max_drift, jnp.max(jnp.where(crossing, edge_shift, zero)))
    return max_drift


def _pde_eikonal_residuals(
    phi: Array,
    h: Array,
    mask: Array,
    sign0: Array,
    eval_mask: Array,
    /,
) -> tuple[Array, Array]:
    """Compute L2 and max `| ||grad(phi)||_2 - 1 |` over `eval_mask`."""
    dtype = phi.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    grad_norm = _godunov_gradient_norm(phi, h, mask, sign0)
    residual = grad_norm - one
    count = jnp.sum(eval_mask)
    has_cells = count > 0
    sum_sq = jnp.sum(jnp.where(eval_mask, residual * residual, zero))
    res_l2 = jnp.where(
        has_cells,
        jnp.sqrt(sum_sq / jnp.maximum(count.astype(dtype), one)),
        nan,
    )
    res_max = jnp.where(
        has_cells,
        jnp.max(jnp.where(eval_mask, jnp.abs(residual), zero)),
        nan,
    )
    return res_l2, res_max


@checked
def reinitialize_sdf_pde(
    phi: ArrayLike,
    spacing: ArrayLike,
    /,
    *,
    policy: RussoSmerekaPolicy | None = None,
    active_mask: ArrayLike | None = None,
) -> tuple[Array, SDFReinitializationEvidence]:
    """Pure-JAX Russo-Smereka (2000) subcell-corrected PDE SDF reinitialization.

    Supports 2D `(nx, ny)` and 3D `(nx, ny, nz)` uniform grids, runs inside
    `jax.jit` with zero host synchronization, and masks inactive cells cleanly.
    """
    policy_ = RussoSmerekaPolicy() if policy is None else policy
    phi0_raw, h, mask, spacing_valid = _validate_pde_inputs(phi, spacing, active_mask)
    dtype = phi0_raw.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    h_safe = jnp.where(jnp.isfinite(h) & (h > zero), h, one)
    phi0_active = jnp.where(mask, phi0_raw, zero)

    sign0, is_interface, subcell_distance = _subcell_interface_data(
        phi0_active, h_safe, mask, policy_.interface_tolerance
    )
    h_min = jnp.min(h_safe)
    cfl = jnp.asarray(policy_.cfl, dtype=dtype)
    dt = cfl * h_min

    def step(_: Array, current: Array) -> Array:
        grad_norm = _godunov_gradient_norm(current, h_safe, mask, sign0)
        away_update = current - dt * sign0 * (grad_norm - one)
        interface_update = current - cfl * (sign0 * jnp.abs(current) - subcell_distance)
        updated = jnp.where(is_interface, interface_update, away_update)
        return jnp.where(mask, updated, current)

    phi_active = jax.lax.fori_loop(0, policy_.steps, step, phi0_active)
    phi_final = jnp.where(mask, phi_active, phi0_raw)

    eval_mask = _interior_mask(phi0_raw.shape) & mask
    eikonal_l2, eikonal_max = _pde_eikonal_residuals(
        phi_active, h_safe, mask, sign0, eval_mask
    )
    drift_max = _pde_zero_set_drift(phi0_active, phi_active, h_safe, mask)
    active_finite = jnp.all(jnp.where(mask, jnp.isfinite(phi_active), True))
    has_eval_cells = jnp.any(eval_mask)
    eikonal_tol = jnp.asarray(policy_.eikonal_tolerance, dtype=dtype)
    accepted = (
        spacing_valid
        & has_eval_cells
        & active_finite
        & jnp.isfinite(drift_max)
        & jnp.isfinite(eikonal_l2)
        & jnp.isfinite(eikonal_max)
        & (eikonal_l2 <= eikonal_tol)
    )

    prefix = _reinitialization_provenance_prefix("russo_smereka_pde")
    certificate = FieldCertificate(
        zero_set_accuracy=ZeroSetAccuracy.APPROXIMATE,
        sign_reliability=SignReliability.LOCAL,
        distance_semantics=DistanceSemantics.APPROXIMATE,
        regularity=FieldRegularity.PIECEWISE_SMOOTH,
        safe_step_factor=None,
        validity_region="declared_domain",
        parameter_differentiable=False,
        provenance=(f"{prefix}:{policy_.policy_id}",),
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "sdf-reinitialization-evidence",
            "method": "russo_smereka_pde",
            "policy": policy_.policy_id,
            "grid_shape": tuple(phi0_raw.shape),
            "dtype": str(dtype),
            "masked": active_mask is not None,
        }
    )
    evidence = SDFReinitializationEvidence(
        method="russo_smereka_pde",
        zero_set_drift_max=drift_max.astype(jnp.float64),
        eikonal_residual_l2=eikonal_l2.astype(jnp.float64),
        eikonal_residual_max=eikonal_max.astype(jnp.float64),
        iterations=jnp.asarray(policy_.steps, dtype=jnp.int32),
        certificate=certificate,
        accepted=accepted,
        evidence_id=evidence_id,
    )
    return phi_final, evidence


@final
class ImplicitBoundaryPatchBlend(StrictModule, NonTrainableState):
    """C1/C2 smoothstep blend locking a field near a preserved boundary patch."""

    patch_bvh: TriangleBVH | SegmentBVH
    inner_radius: float = eqx.field(static=True)
    outer_radius: float = eqx.field(static=True)
    profile: BoundaryPatchBlendProfile = eqx.field(static=True)
    blend_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        patch_bvh: TriangleBVH | SegmentBVH,
        inner_radius: float,
        outer_radius: float,
        *,
        profile: BoundaryPatchBlendProfile = "cubic_smoothstep",
    ) -> None:
        r_in = finite_real_scalar(inner_radius, "inner_radius")
        r_out = finite_real_scalar(outer_radius, "outer_radius")
        if r_in < 0.0:
            raise ValueError("inner_radius must be non-negative.")
        if r_out <= r_in:
            raise ValueError("outer_radius must be strictly greater than inner_radius.")
        profile_ = parse(profile, BoundaryPatchBlendProfile, "profile")
        self.patch_bvh = patch_bvh
        self.inner_radius = r_in
        self.outer_radius = r_out
        self.profile = profile_
        self.blend_id = canonical_fingerprint(
            {
                "kind": "implicit-boundary-patch-blend",
                "patch_kind": type(patch_bvh).__name__,
                "patch_bvh": array_tree_fingerprint(patch_bvh),
                "inner_radius": r_in,
                "outer_radius": r_out,
                "profile": profile_,
            }
        )

    def _distance_squared(self, points: ArrayLike, /) -> Array:
        match self.patch_bvh:
            case SegmentBVH():
                return self.patch_bvh.nearest_segments(points).distance_squared[..., 0]
            case TriangleBVH():
                # TriangleBVH.query recomputes closest_point outside the BVH while_loop,
                # preserving reverse-mode differentiability w.r.t. query points.
                closest = self.patch_bvh.query(points).closest_point
                pts = jnp.asarray(points, dtype=closest.dtype)
                offset = closest - pts
                return jnp.sum(offset * offset, axis=-1)
            case _:
                assert_never(self.patch_bvh)

    def weights(self, points: ArrayLike, /) -> Array:
        """Evaluate smoothstep blend weights in `[0, 1]` at `points`."""
        d_sq = self._distance_squared(points)
        dtype = d_sq.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_d_sq = jnp.where(d_sq > zero, d_sq, one)
        distance = jnp.where(d_sq > zero, jnp.sqrt(safe_d_sq), zero)
        r_in = jnp.asarray(self.inner_radius, dtype=dtype)
        r_out = jnp.asarray(self.outer_radius, dtype=dtype)
        t = jnp.clip((distance - r_in) / (r_out - r_in), zero, one)
        match self.profile:
            case "cubic_smoothstep":
                three = jnp.asarray(3.0, dtype=dtype)
                two = jnp.asarray(2.0, dtype=dtype)
                return t * t * (three - two * t)
            case "quintic_smoothstep":
                six = jnp.asarray(6.0, dtype=dtype)
                fifteen = jnp.asarray(15.0, dtype=dtype)
                ten = jnp.asarray(10.0, dtype=dtype)
                return t * t * t * (t * (t * six - fifteen) + ten)
            case _:
                assert_never(self.profile)

    def blend(
        self,
        points: ArrayLike,
        reference_values: ArrayLike,
        design_values: ArrayLike,
        /,
    ) -> Array:
        """Blend `(1 - alpha) * reference + alpha * design` differentiably."""
        alpha = self.weights(points)
        raw_ref = jnp.asarray(reference_values)
        raw_design = jnp.asarray(design_values)
        for name, value in (
            ("reference_values", raw_ref),
            ("design_values", raw_design),
        ):
            if jnp.issubdtype(value.dtype, jnp.bool_) or jnp.issubdtype(
                value.dtype, jnp.complexfloating
            ):
                raise TypeError(f"{name} must have a real numeric dtype.")
            if value.shape != alpha.shape:
                raise ValueError(
                    f"{name} must have shape {alpha.shape}, matching query points."
                )
        if raw_ref.dtype == raw_design.dtype and jnp.issubdtype(
            raw_ref.dtype, jnp.floating
        ):
            target_dtype = raw_ref.dtype
        else:
            target_dtype = alpha.dtype
        alpha_cast = alpha.astype(target_dtype)
        ref = raw_ref.astype(target_dtype)
        design = raw_design.astype(target_dtype)
        one = jnp.asarray(1.0, dtype=target_dtype)
        return (one - alpha_cast) * ref + alpha_cast * design

    @checked
    def certificate(
        self,
        reference: FieldCertificate,
        design: FieldCertificate,
        /,
    ) -> FieldCertificate:
        """Downgrade combined field guarantees honestly across the transition band."""
        zero_set_accuracy = max(
            (reference.zero_set_accuracy, design.zero_set_accuracy),
            key=_ZERO_SET_RANK.__getitem__,
        )
        sign_reliability = max(
            (reference.sign_reliability, design.sign_reliability),
            key=_SIGN_RELIABILITY_RANK.__getitem__,
        )
        regularity = (
            FieldRegularity.NONSMOOTH
            if (
                reference.regularity is FieldRegularity.NONSMOOTH
                or design.regularity is FieldRegularity.NONSMOOTH
            )
            else FieldRegularity.PIECEWISE_SMOOTH
        )
        validity_region = (
            reference.validity_region
            if reference.validity_region == design.validity_region
            else "common_validity_region"
        )
        return FieldCertificate(
            zero_set_accuracy=zero_set_accuracy,
            sign_reliability=sign_reliability,
            distance_semantics=DistanceSemantics.LEVEL_SET,
            regularity=regularity,
            safe_step_factor=None,
            validity_region=validity_region,
            parameter_differentiable=(
                reference.parameter_differentiable and design.parameter_differentiable
            ),
            provenance=(
                *reference.provenance,
                *design.provenance,
                f"implicit-boundary-patch-blend:{self.profile}:{self.blend_id}",
            ),
        )


@final
class SurfaceDistanceTrustPolicy(StrictModule, NonTrainableState):
    """Host-side trust-region policy gating surface displacement between updates."""

    max_percentile_distance: float = eqx.field(static=True)
    percentile: float = eqx.field(static=True)
    max_hausdorff_distance: float | None = eqx.field(static=True)
    certify_hausdorff_bounds: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        max_percentile_distance: float,
        *,
        percentile: float = 0.99,
        max_hausdorff_distance: float | None = None,
        certify_hausdorff_bounds: bool = False,
    ) -> None:
        max_p = finite_real_scalar(max_percentile_distance, "max_percentile_distance")
        if max_p < 0.0:
            raise ValueError("max_percentile_distance must be non-negative.")
        p = finite_real_scalar(percentile, "percentile")
        if not 0.0 < p <= 1.0:
            raise ValueError("percentile must be in (0, 1].")
        max_h = (
            None
            if max_hausdorff_distance is None
            else finite_real_scalar(max_hausdorff_distance, "max_hausdorff_distance")
        )
        if max_h is not None and max_h < 0.0:
            raise ValueError("max_hausdorff_distance must be non-negative when provided.")
        if not isinstance(certify_hausdorff_bounds, bool):
            raise TypeError("certify_hausdorff_bounds must be a bool.")
        self.max_percentile_distance = max_p
        self.percentile = p
        self.max_hausdorff_distance = max_h
        self.certify_hausdorff_bounds = certify_hausdorff_bounds
        self.policy_id = canonical_fingerprint(
            {
                "kind": "surface-distance-trust-policy",
                "max_percentile_distance": max_p,
                "percentile": p,
                "max_hausdorff_distance": max_h,
                "certify_hausdorff_bounds": certify_hausdorff_bounds,
            }
        )


@final
class SurfaceDistanceTrustEvidence(StrictModule, NonTrainableState):
    """Host-side evidence for one symmetric surface-distance trust audit."""

    percentile_distance: float = eqx.field(static=True)
    hausdorff_lower: float = eqx.field(static=True)
    hausdorff_upper: float = eqx.field(static=True)
    hausdorff_certified: bool = eqx.field(static=True)
    accepted: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        percentile_distance: float,
        hausdorff_lower: float,
        hausdorff_upper: float,
        hausdorff_certified: bool,
        accepted: bool,
        evidence_id: str,
    ) -> None:
        p_dist = finite_real_scalar(percentile_distance, "percentile_distance")
        h_low = finite_real_scalar(hausdorff_lower, "hausdorff_lower")
        h_high = finite_real_scalar(hausdorff_upper, "hausdorff_upper")
        if p_dist < 0.0 or h_low < 0.0 or h_high < h_low:
            raise ValueError(
                "Surface distance bounds must be non-negative with "
                "hausdorff_lower <= hausdorff_upper."
            )
        if not isinstance(hausdorff_certified, bool):
            raise TypeError("hausdorff_certified must be a bool.")
        if not isinstance(accepted, bool):
            raise TypeError("accepted must be a bool.")
        evidence_id_ = canonical_identifier(evidence_id, "evidence_id")
        self.percentile_distance = p_dist
        self.hausdorff_lower = h_low
        self.hausdorff_upper = h_high
        self.hausdorff_certified = hausdorff_certified
        self.accepted = accepted
        self.evidence_id = evidence_id_


def _mesh_sample_points(mesh: TriangleMesh, /) -> np.ndarray:
    """Concatenate mesh vertices and face centroids on the host."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    centroids = np.mean(vertices[faces], axis=1)
    return np.concatenate((vertices, centroids), axis=0)


@checked
def audit_surface_distance_trust(
    proposed_mesh: TriangleMesh,
    reference_mesh: TriangleMesh,
    /,
    *,
    policy: SurfaceDistanceTrustPolicy,
) -> SurfaceDistanceTrustEvidence:
    """Host-only trust gate auditing symmetric percentile and Hausdorff surface drift."""
    proposed_samples = _mesh_sample_points(proposed_mesh)
    reference_samples = _mesh_sample_points(reference_mesh)
    proposed_bvh = TriangleBVH(proposed_mesh)
    reference_bvh = TriangleBVH(reference_mesh)

    d_prop_to_ref = np.asarray(
        reference_bvh.query(proposed_samples).distance, dtype=np.float64
    )
    d_ref_to_prop = np.asarray(
        proposed_bvh.query(reference_samples).distance, dtype=np.float64
    )
    percentile_distance = float(
        max(
            float(np.quantile(d_prop_to_ref, policy.percentile)),
            float(np.quantile(d_ref_to_prop, policy.percentile)),
        )
    )
    sampled_max = float(max(float(np.max(d_prop_to_ref)), float(np.max(d_ref_to_prop))))

    certify = policy.certify_hausdorff_bounds or policy.max_hausdorff_distance is not None
    if certify:
        prop_verts = np.asarray(proposed_mesh.vertices, dtype=np.float64)
        prop_faces = np.asarray(proposed_mesh.faces, dtype=np.int32)
        ref_verts = np.asarray(reference_mesh.vertices, dtype=np.float64)
        ref_faces = np.asarray(reference_mesh.faces, dtype=np.int32)
        lo_pr, hi_pr = directed_distance_bounds(
            prop_verts[prop_faces], ref_verts, ref_faces
        )
        lo_rp, hi_rp = directed_distance_bounds(
            ref_verts[ref_faces], prop_verts, prop_faces
        )
        hausdorff_lower = float(max(lo_pr, lo_rp))
        hausdorff_upper = float(max(hi_pr, hi_rp, hausdorff_lower))
        hausdorff_certified = True
    else:
        hausdorff_lower = sampled_max
        hausdorff_upper = sampled_max
        hausdorff_certified = False

    accepted = (percentile_distance <= policy.max_percentile_distance) and (
        policy.max_hausdorff_distance is None
        or hausdorff_upper <= policy.max_hausdorff_distance
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "surface-distance-trust-evidence",
            "policy": policy.policy_id,
            "proposed_source_id": proposed_mesh.source_id,
            "reference_source_id": reference_mesh.source_id,
            "proposed_vertices": array_tree_fingerprint(proposed_mesh.vertices),
            "proposed_faces": array_tree_fingerprint(proposed_mesh.faces),
            "reference_vertices": array_tree_fingerprint(reference_mesh.vertices),
            "reference_faces": array_tree_fingerprint(reference_mesh.faces),
            "percentile_distance": percentile_distance,
            "hausdorff_lower": hausdorff_lower,
            "hausdorff_upper": hausdorff_upper,
            "hausdorff_certified": hausdorff_certified,
            "accepted": accepted,
        }
    )
    return SurfaceDistanceTrustEvidence(
        percentile_distance=percentile_distance,
        hausdorff_lower=hausdorff_lower,
        hausdorff_upper=hausdorff_upper,
        hausdorff_certified=hausdorff_certified,
        accepted=accepted,
        evidence_id=evidence_id,
    )


__all__ = [
    "BoundaryPatchBlendProfile",
    "ImplicitBoundaryPatchBlend",
    "RussoSmerekaPolicy",
    "SDFReinitializationEvidence",
    "SDFReinitializationMethod",
    "SurfaceDistanceTrustEvidence",
    "SurfaceDistanceTrustPolicy",
    "audit_surface_distance_trust",
    "reinitialize_sdf_exact",
    "reinitialize_sdf_pde",
]
