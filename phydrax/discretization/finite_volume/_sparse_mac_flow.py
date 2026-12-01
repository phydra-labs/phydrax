#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Sparse halo-block MAC advection, vorticity confinement, multigrid Poisson, and plume surrogate."""

from __future__ import annotations

from math import isfinite, prod
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike, DTypeLike

from ..._admissibility import (
    AdmissibilityHeader,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    reason_bits_where,
    RegimeWatchSpec,
    safe_norm,
    switch_clip,
    switch_where,
    SwitchDeclaration,
    ValidityReport,
)
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    ArraySpace,
    DenseLinearOperator,
    DenseLU,
    FGMRES,
    GMRES,
    LinearSolvePolicy,
    LinearSolvePreconditioner,
    LinearSystem,
    MaterializationPolicy,
    MultigridCycleKind,
    MultigridCyclePolicy,
    MultigridHierarchy,
    MultigridLevel,
    MultigridPreconditioner,
    OperatorCapabilities,
    OperatorProperties,
    PCG,
    PreconditionerCostEstimate,
    PreconditionerProperties,
    PreconditioningPolicy,
    prepare as prepare_linear_solve,
    solve as solve_linear_system,
    TolerancePolicy,
)
from ...typing import checked, parse
from .._axis import TensorGridPlan, UniformCellAxisSpec
from ..spatial._block_sparse import SparseBlockTopologyPlan
from ..spatial._halo_sparse_blocks import (
    compute_neighbor_block_lut,
    HaloBoundaryMode,
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
    sync_block_halos,
)


type SparseAdvectionScheme = Literal["semi-lagrangian", "maccormack", "bfecc"]
type SparseVelocityLayout = Literal["mac-staggered", "collocated"]
type SparseAdvectionSamplingMode = Literal["adaptive-halo", "halo-local", "global-sparse"]
type SparseMultigridSmoother = Literal["damped-jacobi", "red-black-gauss-seidel"]
type SparseCoarseSolveMethod = Literal["dense-lu", "krylov-pcg", "krylov-gmres"]
type SparsePoissonOuterSolver = Literal["stationary-cycle", "pcg", "fgmres"]
type PlumeModelFidelity = Literal["reduced-order-phenomenological-surrogate"]

VORTICITY_NORM_SWITCH = SwitchDeclaration(
    "sparse_mac_flow.vorticity_norm_guard",
    "Gradient magnitude of vorticity magnitude |grad(|omega|)|",
    smoothness="kink",
    route_note="Zero confinement direction where |grad(|omega|)| <= guard_threshold.",
)
VORTICITY_MODULATION_SWITCH = SwitchDeclaration(
    "sparse_mac_flow.vorticity_modulation",
    "Velocity or scalar field modulation factor for vorticity confinement",
    smoothness="kink",
    route_note="Clamped speed/field ramp suppresses confinement noise in quiescent regions.",
)
ADVECTION_CLAMP_SWITCH = SwitchDeclaration(
    "sparse_mac_flow.maccormack_donor_clamp",
    "8-corner donor [min, max] clamping of MacCormack/BFECC advection correction",
    smoothness="kink",
    route_note="Clamps overshoot/undershoot strictly to predictor donor stencil extrema.",
)
PLUME_IGNITION_SWITCH = SwitchDeclaration(
    "sparse_mac_flow.plume_ignition_gate",
    "Temperature excess above phenomenological ignition threshold",
    smoothness="jump",
    route_note="Activates reduced-order fuel burn when T >= ignition_temperature and fuel > 0.",
)

_PLUME_CAPABILITY_TAG = "reduced-order-plume-surrogate:not-cantera-low-mach-reacting-flow"
_PLUME_DECLARED_ASSUMPTIONS: tuple[str, ...] = (
    "Reduced-order phenomenological 4-channel (T, fuel, burn, smoke) plume surrogate.",
    "Boussinesq thermal buoyancy and soot drag forcing on an incompressible MAC grid.",
    "Prescribed kinematic expansion divergence proportional to phenomenological burn rate.",
)
_PLUME_NEGLECTED_TERMS: tuple[str, ...] = (
    "Detailed elementary chemical kinetics and Cantera thermodynamic state equations.",
    "Multicomponent Fick/Soret species diffusion and variable-density continuity.",
    "Participating-media radiative transfer and acoustic pressure waves.",
)
_DOMAIN_REASON_PLUME_FUEL_NEGATIVE = 1 << (DOMAIN_REASON_SHIFT + 0)
_DOMAIN_REASON_PLUME_SMOKE_NEGATIVE = 1 << (DOMAIN_REASON_SHIFT + 1)

_OCTANT_OFFSETS: np.ndarray = np.asarray(
    (
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ),
    dtype=np.int32,
)


def _positive_float(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return val


def _nonnegative_float(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return val


def _positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _validate_positive_scalar(
    value: ArrayLike,
    name: str,
    dtype: DTypeLike,
    /,
) -> Array:
    """Validate a finite, strictly positive real scalar (JIT-safe via ``eqx.error_if``)."""
    arr = jnp.asarray(value)
    if arr.shape != ():
        raise ValueError(f"{name} must be a real scalar.")
    if jnp.issubdtype(arr.dtype, jnp.bool_) or jnp.issubdtype(
        arr.dtype, jnp.complexfloating
    ):
        raise TypeError(f"{name} must be a real numerical scalar.")
    arr = arr.astype(dtype)
    invalid = (~jnp.isfinite(arr)) | (arr <= jnp.asarray(0.0, dtype=dtype))
    if isinstance(invalid, Tracer):
        return eqx.error_if(arr, invalid, f"{name} must be finite and strictly positive.")
    if bool(invalid):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _resolve_neighbor_slots(
    state: HaloSparseBlockTopologyState,
    mode: HaloBoundaryMode,
    /,
) -> Array:
    """Return 27-neighbor LUT consistent with ``mode`` even when overriding ``state.boundary_mode``."""
    requested_periodic = (
        (True, True, True) if mode == "periodic" else state.plan.periodic_axes
    )
    state_periodic = (
        (True, True, True)
        if state.boundary_mode == "periodic"
        else state.plan.periodic_axes
    )
    if requested_periodic == state_periodic:
        return state.neighbor_slots
    return compute_neighbor_block_lut(state.base, periodic_axes=requested_periodic)


def _validate_scalar_block_field(
    state: HaloSparseBlockTopologyState,
    values: ArrayLike,
    name: str,
    /,
) -> Array:
    arr = jnp.asarray(values)
    expected = (state.plan.block_capacity,) + state.plan.block_shape
    if arr.shape != expected:
        raise ValueError(f"{name} must have shape {expected}; got {arr.shape}.")
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = arr.astype(jnp.float64)
    return arr


def _validate_velocity_field(
    state: HaloSparseBlockTopologyState,
    velocity: ArrayLike,
    /,
) -> Array:
    arr = jnp.asarray(velocity)
    expected = (state.plan.block_capacity,) + state.plan.block_shape + (3,)
    if arr.shape != expected:
        raise ValueError(f"velocity must have shape {expected}; got {arr.shape}.")
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = arr.astype(jnp.float64)
    return arr


def _interior_slice(extent: int, halo_width: int, shift: int = 0, /) -> slice:
    return slice(halo_width + shift, halo_width + extent + shift)


def _mac_to_cell_center_velocity(
    state: HaloSparseBlockTopologyState,
    velocity: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> Array:
    """Average MAC face velocities to cell centers using the 1-voxel halo."""
    u_pad = sync_block_halos(
        state, velocity, ambient_value=0.0, boundary_mode=boundary_mode
    )
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    half = jnp.asarray(0.5, dtype=velocity.dtype)
    ux = half * (u_pad[:, sx, sy, sz, 0] + u_pad[:, sxp, sy, sz, 0])
    uy = half * (u_pad[:, sx, sy, sz, 1] + u_pad[:, sx, syp, sz, 1])
    uz = half * (u_pad[:, sx, sy, sz, 2] + u_pad[:, sx, sy, szp, 2])
    centered = jnp.stack((ux, uy, uz), axis=-1)
    active = state.block_active[:, None, None, None, None]
    return jnp.where(active, centered, jnp.asarray(0.0, dtype=velocity.dtype))


def _mac_face_velocity_vectors(
    state: HaloSparseBlockTopologyState,
    velocity: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array]:
    """Interpolate full 3D velocity vectors at the X, Y, and Z MAC faces via 1-voxel halo."""
    u_pad = sync_block_halos(
        state, velocity, ambient_value=0.0, boundary_mode=boundary_mode
    )
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    q = jnp.asarray(0.25, dtype=velocity.dtype)
    # At x-face (i - 1/2, j, k)
    vx_x = u_pad[:, sx, sy, sz, 0]
    vx_y = q * (
        u_pad[:, sx, sy, sz, 1]
        + u_pad[:, sxm, sy, sz, 1]
        + u_pad[:, sx, syp, sz, 1]
        + u_pad[:, sxm, syp, sz, 1]
    )
    vx_z = q * (
        u_pad[:, sx, sy, sz, 2]
        + u_pad[:, sxm, sy, sz, 2]
        + u_pad[:, sx, sy, szp, 2]
        + u_pad[:, sxm, sy, szp, 2]
    )
    # At y-face (i, j - 1/2, k)
    vy_x = q * (
        u_pad[:, sx, sy, sz, 0]
        + u_pad[:, sx, sym, sz, 0]
        + u_pad[:, sxp, sy, sz, 0]
        + u_pad[:, sxp, sym, sz, 0]
    )
    vy_y = u_pad[:, sx, sy, sz, 1]
    vy_z = q * (
        u_pad[:, sx, sy, sz, 2]
        + u_pad[:, sx, sym, sz, 2]
        + u_pad[:, sx, sy, szp, 2]
        + u_pad[:, sx, sym, szp, 2]
    )
    # At z-face (i, j, k - 1/2)
    vz_x = q * (
        u_pad[:, sx, sy, sz, 0]
        + u_pad[:, sx, sy, szm, 0]
        + u_pad[:, sxp, sy, sz, 0]
        + u_pad[:, sxp, sy, szm, 0]
    )
    vz_y = q * (
        u_pad[:, sx, sy, sz, 1]
        + u_pad[:, sx, sy, szm, 1]
        + u_pad[:, sx, syp, sz, 1]
        + u_pad[:, sx, syp, szm, 1]
    )
    vz_z = u_pad[:, sx, sy, sz, 2]
    return (
        jnp.stack((vx_x, vx_y, vx_z), axis=-1),
        jnp.stack((vy_x, vy_y, vy_z), axis=-1),
        jnp.stack((vz_x, vz_y, vz_z), axis=-1),
    )


def _cell_center_to_mac_force(
    state: HaloSparseBlockTopologyState,
    center_force: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> Array:
    """Interpolate cell-centered 3D force to MAC faces using the 1-voxel halo."""
    f_pad = sync_block_halos(
        state, center_force, ambient_value=0.0, boundary_mode=boundary_mode
    )
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    half = jnp.asarray(0.5, dtype=center_force.dtype)
    fx = half * (f_pad[:, sx, sy, sz, 0] + f_pad[:, sxm, sy, sz, 0])
    fy = half * (f_pad[:, sx, sy, sz, 1] + f_pad[:, sx, sym, sz, 1])
    fz = half * (f_pad[:, sx, sy, sz, 2] + f_pad[:, sx, sy, szm, 2])
    out = jnp.stack((fx, fy, fz), axis=-1)
    active = state.block_active[:, None, None, None, None]
    return jnp.where(active, out, jnp.asarray(0.0, dtype=center_force.dtype))


def _sample_halo_local_trilinear(
    padded_field: Array,
    displacement_voxels: Array,
    halo_width: int,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Trilinear interpolation & 8-corner [min, max] strictly inside padded blocks."""
    cap, px, py, pz = padded_field.shape[:4]
    bx, by, bz = px - 2 * halo_width, py - 2 * halo_width, pz - 2 * halo_width
    trailing = padded_field.shape[4:]
    dtype = padded_field.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)

    ix = jnp.arange(bx, dtype=dtype)[None, :, None, None] + jnp.asarray(
        halo_width, dtype=dtype
    )
    iy = jnp.arange(by, dtype=dtype)[None, None, :, None] + jnp.asarray(
        halo_width, dtype=dtype
    )
    iz = jnp.arange(bz, dtype=dtype)[None, None, None, :] + jnp.asarray(
        halo_width, dtype=dtype
    )
    qx = ix + displacement_voxels[..., 0]
    qy = iy + displacement_voxels[..., 1]
    qz = iz + displacement_voxels[..., 2]

    max_x = jnp.asarray(px - 1, dtype=dtype)
    max_y = jnp.asarray(py - 1, dtype=dtype)
    max_z = jnp.asarray(pz - 1, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    in_halo = (
        (qx >= zero)
        & (qx <= max_x)
        & (qy >= zero)
        & (qy <= max_y)
        & (qz >= zero)
        & (qz <= max_z)
    )
    qx_c = jnp.clip(qx, zero, max_x)
    qy_c = jnp.clip(qy, zero, max_y)
    qz_c = jnp.clip(qz, zero, max_z)

    x0 = jnp.clip(
        jnp.floor(qx_c).astype(jnp.int32), zero_i, jnp.asarray(px - 2, dtype=jnp.int32)
    )
    y0 = jnp.clip(
        jnp.floor(qy_c).astype(jnp.int32), zero_i, jnp.asarray(py - 2, dtype=jnp.int32)
    )
    z0 = jnp.clip(
        jnp.floor(qz_c).astype(jnp.int32), zero_i, jnp.asarray(pz - 2, dtype=jnp.int32)
    )
    fx = (qx_c - x0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))
    fy = (qy_c - y0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))
    fz = (qz_c - z0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))

    b_idx = jnp.arange(cap, dtype=jnp.int32)[:, None, None, None]
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    c000 = padded_field[b_idx, x0, y0, z0]
    c001 = padded_field[b_idx, x0, y0, z1]
    c010 = padded_field[b_idx, x0, y1, z0]
    c011 = padded_field[b_idx, x0, y1, z1]
    c100 = padded_field[b_idx, x1, y0, z0]
    c101 = padded_field[b_idx, x1, y0, z1]
    c110 = padded_field[b_idx, x1, y1, z0]
    c111 = padded_field[b_idx, x1, y1, z1]

    c00 = c000 * (one - fz) + c001 * fz
    c01 = c010 * (one - fz) + c011 * fz
    c10 = c100 * (one - fz) + c101 * fz
    c11 = c110 * (one - fz) + c111 * fz
    c0 = c00 * (one - fy) + c01 * fy
    c1 = c10 * (one - fy) + c11 * fy
    sampled = c0 * (one - fx) + c1 * fx

    corners = jnp.stack((c000, c001, c010, c011, c100, c101, c110, c111), axis=0)
    return sampled, jnp.min(corners, axis=0), jnp.max(corners, axis=0), in_halo


def _sample_global_sparse_trilinear(
    state: HaloSparseBlockTopologyState,
    interior_field: Array,
    displacement_voxels: Array,
    ambient_value: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array]:
    """Arbitrary-CFL trilinear sample & 8-corner [min, max] via sparse block lookup."""
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    nx, ny, nz = state.plan.logical_shape
    trailing = interior_field.shape[4:]
    dtype = interior_field.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    coords = state.block_coordinates.astype(jnp.int32)
    base_x = (
        coords[:, 0, None, None, None] * bx
        + jnp.arange(bx, dtype=jnp.int32)[None, :, None, None]
    )
    base_y = (
        coords[:, 1, None, None, None] * by
        + jnp.arange(by, dtype=jnp.int32)[None, None, :, None]
    )
    base_z = (
        coords[:, 2, None, None, None] * bz
        + jnp.arange(bz, dtype=jnp.int32)[None, None, None, :]
    )
    qx = base_x.astype(dtype) + displacement_voxels[..., 0]
    qy = base_y.astype(dtype) + displacement_voxels[..., 1]
    qz = base_z.astype(dtype) + displacement_voxels[..., 2]

    x0 = jnp.floor(qx).astype(jnp.int32)
    y0 = jnp.floor(qy).astype(jnp.int32)
    z0 = jnp.floor(qz).astype(jnp.int32)
    fx = (qx - x0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))
    fy = (qy - y0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))
    fz = (qz - z0.astype(dtype)).reshape((cap, bx, by, bz) + (1,) * len(trailing))

    periodic = (
        (True, True, True) if boundary_mode == "periodic" else state.plan.periodic_axes
    )
    ambient_bcast = ambient_value.reshape((1, 1, 1, 1) + trailing)
    shape_tuple = (nx, ny, nz)
    block_tuple = (bx, by, bz)

    def gather_corner(ox: int, oy: int, oz: int) -> Array:
        raw = (x0 + ox, y0 + oy, z0 + oz)
        resolved: list[Array] = []
        in_dom = jnp.broadcast_to(
            state.block_active[:, None, None, None], (cap, bx, by, bz)
        )
        for axis in range(3):
            c = raw[axis]
            size = shape_tuple[axis]
            if periodic[axis]:
                c = jnp.mod(c, jnp.asarray(size, dtype=jnp.int32))
            else:
                match boundary_mode:
                    case "ambient" | "periodic":
                        in_dom = in_dom & (c >= 0) & (c < size)
                        c = jnp.clip(c, 0, size - 1)
                    case "zero-gradient":
                        c = jnp.clip(c, 0, size - 1)
                    case unreachable:
                        assert_never(unreachable)
            resolved.append(c)
        b_coords = jnp.stack(
            tuple(resolved[a] // block_tuple[a] for a in range(3)), axis=-1
        )
        l_coords = tuple(resolved[a] % block_tuple[a] for a in range(3))
        keys = state.plan.topology_plan._encode_block_coordinates(b_coords)
        lookup = state.base.groups.lookup(keys, valid=in_dom)
        valid = lookup.supported & in_dom
        safe_slot = jnp.where(valid, lookup.group_slots, jnp.asarray(0, dtype=jnp.int32))
        gathered = interior_field[safe_slot, l_coords[0], l_coords[1], l_coords[2]]
        valid_bcast = valid.reshape((cap, bx, by, bz) + (1,) * len(trailing))
        return jnp.where(valid_bcast, gathered, ambient_bcast)

    c000 = gather_corner(0, 0, 0)
    c001 = gather_corner(0, 0, 1)
    c010 = gather_corner(0, 1, 0)
    c011 = gather_corner(0, 1, 1)
    c100 = gather_corner(1, 0, 0)
    c101 = gather_corner(1, 0, 1)
    c110 = gather_corner(1, 1, 0)
    c111 = gather_corner(1, 1, 1)
    c00 = c000 * (one - fz) + c001 * fz
    c01 = c010 * (one - fz) + c011 * fz
    c10 = c100 * (one - fz) + c101 * fz
    c11 = c110 * (one - fz) + c111 * fz
    c0 = c00 * (one - fy) + c01 * fy
    c1 = c10 * (one - fy) + c11 * fy
    sampled = c0 * (one - fx) + c1 * fx
    corners = jnp.stack((c000, c001, c010, c011, c100, c101, c110, c111), axis=0)
    return sampled, jnp.min(corners, axis=0), jnp.max(corners, axis=0)


def _sample_with_mode(
    state: HaloSparseBlockTopologyState,
    interior_field: Array,
    padded_field: Array,
    displacement_voxels: Array,
    ambient_value: Array,
    boundary_mode: HaloBoundaryMode,
    sampling_mode: SparseAdvectionSamplingMode,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Dispatch halo-local vs global-sparse trilinear sampling with halo watermark."""
    match sampling_mode:
        case "halo-local":
            val, lo, hi, in_halo = _sample_halo_local_trilinear(
                padded_field, displacement_voxels, state.plan.halo_width
            )
            active = state.block_active[:, None, None, None]
            exceeded = jnp.any(active & (~in_halo))
            return val, lo, hi, exceeded
        case "global-sparse":
            val, lo, hi = _sample_global_sparse_trilinear(
                state, interior_field, displacement_voxels, ambient_value, boundary_mode
            )
            return val, lo, hi, jnp.asarray(False, dtype=jnp.bool_)
        case "adaptive-halo":
            w = jnp.asarray(state.plan.halo_width, dtype=displacement_voxels.dtype)
            active = state.block_active[:, None, None, None, None]
            exceeded = jnp.any(active & (jnp.abs(displacement_voxels) > w))

            def fast_path(_unused: None) -> tuple[Array, Array, Array]:
                v, lo, hi, _in_halo = _sample_halo_local_trilinear(
                    padded_field, displacement_voxels, state.plan.halo_width
                )
                return v, lo, hi

            def slow_path(_unused: None) -> tuple[Array, Array, Array]:
                return _sample_global_sparse_trilinear(
                    state,
                    interior_field,
                    displacement_voxels,
                    ambient_value,
                    boundary_mode,
                )

            val, lo, hi = jax.lax.cond(exceeded, slow_path, fast_path, None)
            return val, lo, hi, exceeded
        case unreachable:
            assert_never(unreachable)


def _trace_characteristic(
    state: HaloSparseBlockTopologyState,
    sample_velocity: Array,
    velocity_padded: Array,
    step_dt: Array,
    sign: float,
    spacing: Array,
    boundary_mode: HaloBoundaryMode,
    sampling_mode: SparseAdvectionSamplingMode,
    /,
) -> Array:
    """Midpoint RK2 characteristic displacement in voxel units."""
    dtype = sample_velocity.dtype
    inv_h = jnp.reciprocal(spacing.astype(dtype))
    half_disp = (
        jnp.asarray(0.5 * sign, dtype=dtype)
        * step_dt
        * sample_velocity
        * inv_h[None, None, None, None, :]
    )
    zero_vec = jnp.zeros((3,), dtype=dtype)
    vel_mid, _, _, _ = _sample_with_mode(
        state,
        sample_velocity,
        velocity_padded,
        half_disp,
        zero_vec,
        boundary_mode,
        sampling_mode,
    )
    return (
        jnp.asarray(sign, dtype=dtype)
        * step_dt
        * vel_mid
        * inv_h[None, None, None, None, :]
    )


def _apply_damping_and_fade(
    values: Array,
    ambient: Array,
    dt: Array,
    damping_rate: float,
    fade_rate: float,
    /,
) -> Array:
    """Apply exponential damping and optional linear fade toward ambient without crossing."""
    dtype = values.dtype
    out = values
    if damping_rate > 0.0:
        decay = jnp.exp(-jnp.asarray(damping_rate, dtype=dtype) * dt)
        out = ambient + decay * (out - ambient)
    if fade_rate > 0.0:
        delta = out - ambient
        step_fade = jnp.asarray(fade_rate, dtype=dtype) * dt
        reduced_mag = jnp.maximum(
            jnp.abs(delta) - step_fade, jnp.asarray(0.0, dtype=dtype)
        )
        out = ambient + jnp.sign(delta) * reduced_mag
    return out


@final
class SparseMACAdvectionResult(StrictModule):
    """Advected sparse block field with donor clamping and CFL evidence."""

    values: Array
    raw_values: Array
    donor_lower: Array
    donor_upper: Array
    limiter_active_count: Array
    max_cfl: Array
    halo_exceeded: Array
    finite: Array
    successful: Array
    scheme: SparseAdvectionScheme = eqx.field(static=True)
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class SparseMACAdvectionPlan(StrictModule, NonTrainableState):
    """2-pass clamped MacCormack / BFECC / SL advection plan on halo sparse blocks."""

    halo_plan: HaloSparseBlockTopologyPlan
    scheme: SparseAdvectionScheme = eqx.field(static=True)
    velocity_layout: SparseVelocityLayout = eqx.field(static=True)
    sampling_mode: SparseAdvectionSamplingMode = eqx.field(static=True)
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    correction_strength: float = eqx.field(static=True)
    damping_rate: float = eqx.field(static=True)
    fade_rate: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        halo_plan: HaloSparseBlockTopologyPlan,
        /,
        *,
        scheme: SparseAdvectionScheme = "maccormack",
        velocity_layout: SparseVelocityLayout = "mac-staggered",
        sampling_mode: SparseAdvectionSamplingMode = "adaptive-halo",
        boundary_mode: HaloBoundaryMode | None = None,
        correction_strength: float = 1.0,
        damping_rate: float = 0.0,
        fade_rate: float = 0.0,
    ) -> None:
        scheme_ = parse(scheme, SparseAdvectionScheme, "scheme")
        layout_ = parse(velocity_layout, SparseVelocityLayout, "velocity_layout")
        sampling_ = parse(sampling_mode, SparseAdvectionSamplingMode, "sampling_mode")
        mode_ = (
            halo_plan.default_boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        corr = float(correction_strength)
        if not isfinite(corr) or not (0.0 <= corr <= 1.0):
            raise ValueError("correction_strength must lie in [0, 1].")
        damp = _nonnegative_float(damping_rate, "damping_rate")
        fade = _nonnegative_float(fade_rate, "fade_rate")
        self.halo_plan = halo_plan
        self.scheme = scheme_
        self.velocity_layout = layout_
        self.sampling_mode = sampling_
        self.boundary_mode = mode_
        self.correction_strength = corr
        self.damping_rate = damp
        self.fade_rate = fade
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-mac-advection-plan",
                "halo_plan": halo_plan.plan_id,
                "scheme": scheme_,
                "velocity_layout": layout_,
                "sampling_mode": sampling_,
                "boundary_mode": mode_,
                "correction_strength": corr,
                "damping_rate": damp,
                "fade_rate": fade,
            }
        )

    def prepare(
        self,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> PreparedSparseMACAdvection:
        """Prepare voxel spacing and static advection metadata."""
        return PreparedSparseMACAdvection(self, dtype=dtype)


@final
class PreparedSparseMACAdvection(StrictModule, NonTrainableState):
    """Prepared sparse halo-block MacCormack / BFECC advection operator."""

    plan: SparseMACAdvectionPlan
    voxel_spacing: Array
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: SparseMACAdvectionPlan,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        spacing = plan.halo_plan.voxel_spacing(dtype=dtype)
        self.plan = plan
        self.voxel_spacing = spacing
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-sparse-mac-advection",
                "plan": plan.plan_id,
                "dtype": jnp.dtype(dtype).name,
            }
        )

    def _advect_scheme_step(
        self,
        state: HaloSparseBlockTopologyState,
        clean_field: Array,
        predictor: Array,
        advecting_velocity: Array,
        vel_pad: Array,
        dep_disp: Array,
        dt: Array,
        spacing: Array,
        ambient: Array,
        mode: HaloBoundaryMode,
        halo_exc_bwd: Array,
        /,
    ) -> tuple[Array, Array]:
        dtype = clean_field.dtype
        match self.plan.scheme:
            case "semi-lagrangian":
                return predictor, halo_exc_bwd
            case "maccormack":
                ret_disp = _trace_characteristic(
                    state,
                    advecting_velocity,
                    vel_pad,
                    dt,
                    1.0,
                    spacing,
                    mode,
                    self.plan.sampling_mode,
                )
                pred_pad = sync_block_halos(
                    state, predictor, ambient_value=ambient, boundary_mode=mode
                )
                reverse, _, _, halo_exc_fwd = _sample_with_mode(
                    state,
                    predictor,
                    pred_pad,
                    ret_disp,
                    ambient,
                    mode,
                    self.plan.sampling_mode,
                )
                alpha = jnp.asarray(0.5 * self.plan.correction_strength, dtype=dtype)
                raw = predictor + alpha * (clean_field - reverse)
                return raw, halo_exc_bwd | halo_exc_fwd
            case "bfecc":
                ret_disp = _trace_characteristic(
                    state,
                    advecting_velocity,
                    vel_pad,
                    dt,
                    1.0,
                    spacing,
                    mode,
                    self.plan.sampling_mode,
                )
                pred_pad = sync_block_halos(
                    state, predictor, ambient_value=ambient, boundary_mode=mode
                )
                reverse, _, _, halo_exc_fwd = _sample_with_mode(
                    state,
                    predictor,
                    pred_pad,
                    ret_disp,
                    ambient,
                    mode,
                    self.plan.sampling_mode,
                )
                alpha = jnp.asarray(0.5 * self.plan.correction_strength, dtype=dtype)
                compensated = clean_field + alpha * (clean_field - reverse)
                comp_pad = sync_block_halos(
                    state, compensated, ambient_value=ambient, boundary_mode=mode
                )
                raw, _, _, halo_exc_comp = _sample_with_mode(
                    state,
                    compensated,
                    comp_pad,
                    dep_disp,
                    ambient,
                    mode,
                    self.plan.sampling_mode,
                )
                return raw, halo_exc_bwd | halo_exc_fwd | halo_exc_comp
            case unreachable:
                assert_never(unreachable)

    def _advect_field_with_vel(
        self,
        state: HaloSparseBlockTopologyState,
        field: Array,
        advecting_velocity: Array,
        dt: Array,
        ambient: Array,
        mode: HaloBoundaryMode,
        /,
    ) -> SparseMACAdvectionResult:
        dtype = field.dtype
        trailing = field.shape[4:]
        active_mask = state.block_active.reshape(
            (state.plan.block_capacity, 1, 1, 1) + (1,) * len(trailing)
        )
        ambient_bcast = ambient.reshape((1, 1, 1, 1) + trailing)
        clean_field = jnp.where(active_mask, field, ambient_bcast)
        padded_field = sync_block_halos(
            state, clean_field, ambient_value=ambient, boundary_mode=mode
        )
        vel_pad = sync_block_halos(
            state, advecting_velocity, ambient_value=0.0, boundary_mode=mode
        )
        spacing = self.voxel_spacing.astype(dtype)
        dep_disp = _trace_characteristic(
            state,
            advecting_velocity,
            vel_pad,
            dt,
            -1.0,
            spacing,
            mode,
            self.plan.sampling_mode,
        )
        predictor, donor_lo, donor_hi, halo_exc_bwd = _sample_with_mode(
            state,
            clean_field,
            padded_field,
            dep_disp,
            ambient,
            mode,
            self.plan.sampling_mode,
        )
        raw, halo_exc = self._advect_scheme_step(
            state,
            clean_field,
            predictor,
            advecting_velocity,
            vel_pad,
            dep_disp,
            dt,
            spacing,
            ambient,
            mode,
            halo_exc_bwd,
        )
        clamped = switch_clip(ADVECTION_CLAMP_SWITCH.owner, raw, donor_lo, donor_hi)
        limiter_active = active_mask & ((raw < donor_lo) | (raw > donor_hi))
        damped = _apply_damping_and_fade(
            clamped,
            ambient_bcast,
            dt,
            self.plan.damping_rate,
            self.plan.fade_rate,
        )
        out = jnp.where(active_mask, damped, ambient_bcast)
        cfl_per_cell = jnp.max(jnp.abs(dep_disp), axis=-1)
        max_cfl = jnp.max(
            jnp.where(
                state.block_active[:, None, None, None],
                cfl_per_cell,
                jnp.asarray(0.0, dtype=dtype),
            )
        )
        finite = (
            jnp.all(jnp.isfinite(out))
            & jnp.all(jnp.isfinite(raw))
            & jnp.isfinite(dt)
            & jnp.isfinite(max_cfl)
        )
        return SparseMACAdvectionResult(
            values=out,
            raw_values=jnp.where(active_mask, raw, ambient_bcast),
            donor_lower=jnp.where(active_mask, donor_lo, ambient_bcast),
            donor_upper=jnp.where(active_mask, donor_hi, ambient_bcast),
            limiter_active_count=jnp.sum(limiter_active, dtype=jnp.int32),
            max_cfl=max_cfl,
            halo_exceeded=halo_exc,
            finite=finite,
            successful=finite & state.successful,
            scheme=self.plan.scheme,
            boundary_mode=mode,
            plan_id=self.plan.plan_id,
        )

    @checked
    def advect_scalar(
        self,
        state: HaloSparseBlockTopologyState,
        field: ArrayLike,
        velocity: ArrayLike,
        dt: ArrayLike,
        /,
        *,
        ambient_value: ArrayLike = 0.0,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> SparseMACAdvectionResult:
        """Advect a scalar ``(C, Bx, By, Bz)`` or multi-channel ``(C, Bx, By, Bz, *K)`` field."""
        if state.plan.plan_id != self.plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        mode = (
            self.plan.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        arr = jnp.asarray(field)
        expected_prefix = (state.plan.block_capacity,) + state.plan.block_shape
        if arr.ndim < 4 or arr.shape[:4] != expected_prefix:
            raise ValueError(
                f"field must begin with shape {expected_prefix}; got {arr.shape}."
            )
        if not jnp.issubdtype(arr.dtype, jnp.inexact):
            arr = arr.astype(jnp.float64)
        vel = _validate_velocity_field(state, velocity).astype(arr.dtype)
        step = jnp.asarray(dt, dtype=arr.dtype)
        if step.shape != ():
            raise ValueError("dt must be a scalar.")
        ambient = jnp.asarray(ambient_value, dtype=arr.dtype)
        trailing = arr.shape[4:]
        if ambient.shape == ():
            ambient_arr = jnp.broadcast_to(ambient, trailing)
        elif ambient.shape == trailing:
            ambient_arr = ambient
        else:
            raise ValueError(
                f"ambient_value must be scalar or have trailing shape {trailing}."
            )
        match self.plan.velocity_layout:
            case "mac-staggered":
                center_vel = _mac_to_cell_center_velocity(state, vel, mode)
            case "collocated":
                center_vel = vel
            case unreachable:
                assert_never(unreachable)
        return self._advect_field_with_vel(
            state, arr, center_vel, step, ambient_arr, mode
        )

    @checked
    def advect_velocity(
        self,
        state: HaloSparseBlockTopologyState,
        velocity: ArrayLike,
        dt: ArrayLike,
        /,
        *,
        ambient_velocity: ArrayLike = 0.0,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> SparseMACAdvectionResult:
        """Self-advect 3D velocity at MAC staggered faces or collocated cell centers."""
        if state.plan.plan_id != self.plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        mode = (
            self.plan.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        vel = _validate_velocity_field(state, velocity)
        step = jnp.asarray(dt, dtype=vel.dtype)
        if step.shape != ():
            raise ValueError("dt must be a scalar.")
        amb = jnp.asarray(ambient_velocity, dtype=vel.dtype)
        if amb.shape == ():
            amb_vec = jnp.broadcast_to(amb, (3,))
        elif amb.shape == (3,):
            amb_vec = amb
        else:
            raise ValueError("ambient_velocity must be scalar or shape (3,).")

        match self.plan.velocity_layout:
            case "collocated":
                return self._advect_field_with_vel(state, vel, vel, step, amb_vec, mode)
            case "mac-staggered":
                face_vels = _mac_face_velocity_vectors(state, vel, mode)
                comp_results = tuple(
                    self._advect_field_with_vel(
                        state, vel[..., axis], face_vels[axis], step, amb_vec[axis], mode
                    )
                    for axis in range(3)
                )
                values = jnp.stack(tuple(r.values for r in comp_results), axis=-1)
                raw = jnp.stack(tuple(r.raw_values for r in comp_results), axis=-1)
                d_lo = jnp.stack(tuple(r.donor_lower for r in comp_results), axis=-1)
                d_hi = jnp.stack(tuple(r.donor_upper for r in comp_results), axis=-1)
                lim_count = (
                    comp_results[0].limiter_active_count
                    + comp_results[1].limiter_active_count
                    + comp_results[2].limiter_active_count
                )
                max_cfl = jnp.maximum(
                    jnp.maximum(comp_results[0].max_cfl, comp_results[1].max_cfl),
                    comp_results[2].max_cfl,
                )
                halo_exc = (
                    comp_results[0].halo_exceeded
                    | comp_results[1].halo_exceeded
                    | comp_results[2].halo_exceeded
                )
                finite = (
                    comp_results[0].finite
                    & comp_results[1].finite
                    & comp_results[2].finite
                )
                return SparseMACAdvectionResult(
                    values=values,
                    raw_values=raw,
                    donor_lower=d_lo,
                    donor_upper=d_hi,
                    limiter_active_count=lim_count,
                    max_cfl=max_cfl,
                    halo_exceeded=halo_exc,
                    finite=finite,
                    successful=finite & state.successful,
                    scheme=self.plan.scheme,
                    boundary_mode=mode,
                    plan_id=self.plan.plan_id,
                )
            case unreachable:
                assert_never(unreachable)


# ---------------------------------------------------------------------------
# Vorticity Confinement (2-pass halo-padded central differences)
# ---------------------------------------------------------------------------


@final
class VorticityConfinementResult(StrictModule):
    """Vorticity field, normalized confinement direction, and modulated force."""

    vorticity: Array
    vorticity_magnitude: Array
    confinement_direction: Array
    modulation: Array
    force: Array
    max_vorticity: Array
    finite: Array
    successful: Array
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class SparseVorticityConfinementPlan(StrictModule, NonTrainableState):
    """2-pass halo-padded central-difference vorticity confinement plan."""

    halo_plan: HaloSparseBlockTopologyPlan
    confinement_strength: float = eqx.field(static=True)
    velocity_layout: SparseVelocityLayout = eqx.field(static=True)
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    norm_guard_threshold: float = eqx.field(static=True)
    speed_modulation_scale: float | None = eqx.field(static=True)
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        halo_plan: HaloSparseBlockTopologyPlan,
        /,
        *,
        confinement_strength: float = 0.25,
        velocity_layout: SparseVelocityLayout = "mac-staggered",
        boundary_mode: HaloBoundaryMode | None = None,
        norm_guard_threshold: float = 1.0e-8,
        speed_modulation_scale: float | None = None,
    ) -> None:
        eps = _nonnegative_float(confinement_strength, "confinement_strength")
        layout_ = parse(velocity_layout, SparseVelocityLayout, "velocity_layout")
        mode_ = (
            halo_plan.default_boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        guard = _positive_float(norm_guard_threshold, "norm_guard_threshold")
        speed_scale = (
            None
            if speed_modulation_scale is None
            else _positive_float(speed_modulation_scale, "speed_modulation_scale")
        )
        self.halo_plan = halo_plan
        self.confinement_strength = eps
        self.velocity_layout = layout_
        self.boundary_mode = mode_
        self.norm_guard_threshold = guard
        self.speed_modulation_scale = speed_scale
        self.switch_declarations = (
            VORTICITY_NORM_SWITCH,
            VORTICITY_MODULATION_SWITCH,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-vorticity-confinement-plan",
                "halo_plan": halo_plan.plan_id,
                "confinement_strength": eps,
                "velocity_layout": layout_,
                "boundary_mode": mode_,
                "norm_guard_threshold": guard,
                "speed_modulation_scale": speed_scale,
            }
        )

    @checked
    def evaluate(
        self,
        state: HaloSparseBlockTopologyState,
        velocity: ArrayLike,
        /,
        *,
        modulation_field: ArrayLike | None = None,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> VorticityConfinementResult:
        """Compute 2-pass curl omega, N = grad(|omega|) / safe_norm, and eps*h*(N x omega)."""
        if state.plan.plan_id != self.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        mode = (
            self.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        vel = _validate_velocity_field(state, velocity)
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)

        match self.velocity_layout:
            case "mac-staggered":
                u_center = _mac_to_cell_center_velocity(state, vel, mode)
            case "collocated":
                u_center = vel
            case unreachable:
                assert_never(unreachable)

        spacing = self.halo_plan.voxel_spacing(dtype=dtype)
        hx, hy, hz = spacing[0], spacing[1], spacing[2]
        h_char = jnp.cbrt(hx * hy * hz)
        bx, by, bz = state.plan.block_shape
        w = state.plan.halo_width
        sx, sy, sz = (
            _interior_slice(bx, w),
            _interior_slice(by, w),
            _interior_slice(bz, w),
        )
        sxm, sym, szm = (
            _interior_slice(bx, w, -1),
            _interior_slice(by, w, -1),
            _interior_slice(bz, w, -1),
        )
        sxp, syp, szp = (
            _interior_slice(bx, w, 1),
            _interior_slice(by, w, 1),
            _interior_slice(bz, w, 1),
        )

        # Pass 1: central-difference curl omega = curl(u)
        u_pad = sync_block_halos(state, u_center, ambient_value=0.0, boundary_mode=mode)
        duz_dy = (u_pad[:, sx, syp, sz, 2] - u_pad[:, sx, sym, sz, 2]) / (two * hy)
        duy_dz = (u_pad[:, sx, sy, szp, 1] - u_pad[:, sx, sy, szm, 1]) / (two * hz)
        dux_dz = (u_pad[:, sx, sy, szp, 0] - u_pad[:, sx, sy, szm, 0]) / (two * hz)
        duz_dx = (u_pad[:, sxp, sy, sz, 2] - u_pad[:, sxm, sy, sz, 2]) / (two * hx)
        duy_dx = (u_pad[:, sxp, sy, sz, 1] - u_pad[:, sxm, sy, sz, 1]) / (two * hx)
        dux_dy = (u_pad[:, sx, syp, sz, 0] - u_pad[:, sx, sym, sz, 0]) / (two * hy)
        omega = jnp.stack((duz_dy - duy_dz, dux_dz - duz_dx, duy_dx - dux_dy), axis=-1)
        active_3d = state.block_active[:, None, None, None]
        omega = jnp.where(active_3d[..., None], omega, zero)
        omega_mag = safe_norm(omega, axis=-1)

        # Pass 2: halo sync |omega| and compute N = grad(|omega|) / safe_norm(grad(|omega|))
        mag_pad = sync_block_halos(
            state, omega_mag, ambient_value=0.0, boundary_mode=mode
        )
        eta_x = (mag_pad[:, sxp, sy, sz] - mag_pad[:, sxm, sy, sz]) / (two * hx)
        eta_y = (mag_pad[:, sx, syp, sz] - mag_pad[:, sx, sym, sz]) / (two * hy)
        eta_z = (mag_pad[:, sx, sy, szp] - mag_pad[:, sx, sy, szm]) / (two * hz)
        eta = jnp.stack((eta_x, eta_y, eta_z), axis=-1)
        eta_norm = safe_norm(eta, axis=-1)
        guard = jnp.asarray(self.norm_guard_threshold, dtype=dtype)
        nonzero = active_3d & (eta_norm > guard)
        safe_denom = jnp.where(nonzero, eta_norm, one)
        direction = switch_where(
            VORTICITY_NORM_SWITCH.owner,
            nonzero[..., None],
            eta / safe_denom[..., None],
            zero,
            indicator=eta_norm - guard,
        )

        modulation = jnp.where(active_3d, one, zero)
        if self.speed_modulation_scale is not None:
            speed = safe_norm(u_center, axis=-1)
            scale = jnp.asarray(self.speed_modulation_scale, dtype=dtype)
            speed_ramp = switch_clip(
                VORTICITY_MODULATION_SWITCH.owner, speed / scale, zero, one
            )
            modulation = modulation * speed_ramp
        if modulation_field is not None:
            mod_arr = _validate_scalar_block_field(
                state, modulation_field, "modulation_field"
            ).astype(dtype)
            modulation = modulation * jnp.maximum(mod_arr, zero)

        eps_h = jnp.asarray(self.confinement_strength, dtype=dtype) * h_char
        force = eps_h * modulation[..., None] * jnp.cross(direction, omega, axis=-1)
        force = jnp.where(active_3d[..., None], force, zero)
        max_vort = jnp.max(jnp.where(active_3d, omega_mag, zero))
        finite = (
            jnp.all(jnp.isfinite(omega))
            & jnp.all(jnp.isfinite(direction))
            & jnp.all(jnp.isfinite(force))
        )
        return VorticityConfinementResult(
            vorticity=omega,
            vorticity_magnitude=omega_mag,
            confinement_direction=direction,
            modulation=modulation,
            force=force,
            max_vorticity=max_vort,
            finite=finite,
            successful=finite & state.successful,
            switch_declarations=self.switch_declarations,
            plan_id=self.plan_id,
        )

    @checked
    def apply_to_velocity(
        self,
        state: HaloSparseBlockTopologyState,
        velocity: ArrayLike,
        dt: ArrayLike,
        /,
        *,
        modulation_field: ArrayLike | None = None,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> tuple[Array, VorticityConfinementResult]:
        """Add ``dt * confinement_force`` to velocity (interpolated to faces if MAC)."""
        mode = (
            self.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        vel = _validate_velocity_field(state, velocity)
        step = jnp.asarray(dt, dtype=vel.dtype)
        if step.shape != ():
            raise ValueError("dt must be a scalar.")
        result = self.evaluate(
            state, vel, modulation_field=modulation_field, boundary_mode=mode
        )
        match self.velocity_layout:
            case "mac-staggered":
                delta_u = step * _cell_center_to_mac_force(state, result.force, mode)
            case "collocated":
                delta_u = step * result.force
            case unreachable:
                assert_never(unreachable)
        active = state.block_active[:, None, None, None, None]
        updated = jnp.where(active, vel + delta_u, jnp.asarray(0.0, dtype=vel.dtype))
        return updated, result


# ---------------------------------------------------------------------------
# Sparse Multi-Level Multigrid Poisson (composing phydrax.linalg.Multigrid*)
# ---------------------------------------------------------------------------


def _negative_laplacian_stencil(
    state: HaloSparseBlockTopologyState,
    pressure: Array,
    spacing: Array,
    boundary_mode: HaloBoundaryMode,
    voxel_active: Array,
    /,
) -> Array:
    """Apply 7-point negative Laplacian ``-L p`` on ``voxel_active`` via 1-voxel halo sync."""
    dtype = pressure.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    p_active = jnp.where(voxel_active, pressure, zero)
    p_pad = sync_block_halos(
        state, p_active, ambient_value=0.0, boundary_mode=boundary_mode
    )
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    two = jnp.asarray(2.0, dtype=dtype)
    inv_hx2 = jnp.reciprocal(spacing[0] * spacing[0])
    inv_hy2 = jnp.reciprocal(spacing[1] * spacing[1])
    inv_hz2 = jnp.reciprocal(spacing[2] * spacing[2])
    center = p_pad[:, sx, sy, sz]

    if boundary_mode == "zero-gradient":
        va_pad = sync_block_halos(
            state, voxel_active, ambient_value=False, boundary_mode="ambient"
        )
        pxm = jnp.where(va_pad[:, sxm, sy, sz], p_pad[:, sxm, sy, sz], center)
        pxp = jnp.where(va_pad[:, sxp, sy, sz], p_pad[:, sxp, sy, sz], center)
        pym = jnp.where(va_pad[:, sx, sym, sz], p_pad[:, sx, sym, sz], center)
        pyp = jnp.where(va_pad[:, sx, syp, sz], p_pad[:, sx, syp, sz], center)
        pzm = jnp.where(va_pad[:, sx, sy, szm], p_pad[:, sx, sy, szm], center)
        pzp = jnp.where(va_pad[:, sx, sy, szp], p_pad[:, sx, sy, szp], center)
    else:
        pxm = p_pad[:, sxm, sy, sz]
        pxp = p_pad[:, sxp, sy, sz]
        pym = p_pad[:, sx, sym, sz]
        pyp = p_pad[:, sx, syp, sz]
        pzm = p_pad[:, sx, sy, szm]
        pzp = p_pad[:, sx, sy, szp]

    lap = (
        (two * center - pxm - pxp) * inv_hx2
        + (two * center - pym - pyp) * inv_hy2
        + (two * center - pzm - pzp) * inv_hz2
    )
    diag_scale = two * (inv_hx2 + inv_hy2 + inv_hz2)
    return jnp.where(voxel_active, lap, diag_scale * pressure)


def _negative_laplacian_diagonal(
    state: HaloSparseBlockTopologyState,
    spacing: Array,
    boundary_mode: HaloBoundaryMode,
    voxel_active: Array,
    /,
) -> Array:
    """Exact diagonal of ``-L`` on active voxels (and ``diag_scale`` on inactive)."""
    dtype = spacing.dtype
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    inv_hx2 = jnp.reciprocal(spacing[0] * spacing[0])
    inv_hy2 = jnp.reciprocal(spacing[1] * spacing[1])
    inv_hz2 = jnp.reciprocal(spacing[2] * spacing[2])
    two = jnp.asarray(2.0, dtype=dtype)
    full_diag = two * (inv_hx2 + inv_hy2 + inv_hz2)
    if boundary_mode != "zero-gradient":
        return jnp.full((cap, bx, by, bz), full_diag, dtype=dtype)
    # Under zero-gradient Neumann boundaries, inactive neighbor voxels reduce the diagonal.
    va_pad = sync_block_halos(
        state, voxel_active.astype(dtype), ambient_value=0.0, boundary_mode="ambient"
    )
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    nx_count = va_pad[:, sxm, sy, sz] + va_pad[:, sxp, sy, sz]
    ny_count = va_pad[:, sx, sym, sz] + va_pad[:, sx, syp, sz]
    nz_count = va_pad[:, sx, sy, szm] + va_pad[:, sx, sy, szp]
    neumann_diag = nx_count * inv_hx2 + ny_count * inv_hy2 + nz_count * inv_hz2
    safe_diag = jnp.where(
        neumann_diag > jnp.asarray(0.0, dtype=dtype), neumann_diag, full_diag
    )
    return jnp.where(voxel_active, safe_diag, full_diag)


def _is_statically_spd(
    state: HaloSparseBlockTopologyState,
    boundary_mode: HaloBoundaryMode,
    /,
) -> bool:
    """True when ``-L`` is mathematically guaranteed SPD for every active block subset."""
    return boundary_mode == "ambient" and not all(state.plan.periodic_axes)


def _has_dirichlet_boundary(
    state: HaloSparseBlockTopologyState,
    boundary_mode: HaloBoundaryMode,
    voxel_active: Array,
    /,
) -> Array:
    """Pure-JAX check for whether any active voxel borders a Dirichlet ambient face."""
    if boundary_mode == "zero-gradient":
        return jnp.asarray(False, dtype=jnp.bool_)
    any_active = jnp.any(voxel_active)
    va_pad = sync_block_halos(
        state, voxel_active, ambient_value=False, boundary_mode=boundary_mode
    )
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    all_nbrs_active = (
        va_pad[:, sxm, sy, sz]
        & va_pad[:, sxp, sy, sz]
        & va_pad[:, sx, sym, sz]
        & va_pad[:, sx, syp, sz]
        & va_pad[:, sx, sy, szm]
        & va_pad[:, sx, sy, szp]
    )
    has_open_face = jnp.any(voxel_active & (~all_nbrs_active))
    return (~any_active) | has_open_face


@final
class _SparsePoissonOperator(AbstractLinearOperator, NonTrainableState):
    """Matrix-free 7-point negative Laplacian operator on ``HaloSparseBlockTopologyState``."""

    state: HaloSparseBlockTopologyState
    spacing: Array
    voxel_active: Array
    diagonal: Array
    has_dirichlet_boundary: Array
    array_space: ArraySpace
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    strictly_positive_definite: bool = eqx.field(static=True)

    def __init__(
        self,
        state: HaloSparseBlockTopologyState,
        spacing: Array,
        boundary_mode: HaloBoundaryMode,
        voxel_active: Array,
        /,
        *,
        has_dirichlet_boundary: Array,
        strictly_positive_definite: bool,
        operator_id: str | None = None,
    ) -> None:
        shape = (state.plan.block_capacity,) + state.plan.block_shape
        space = ArraySpace(shape, dtype=spacing.dtype)
        self.state = state
        self.spacing = spacing
        self.voxel_active = voxel_active
        self.diagonal = _negative_laplacian_diagonal(
            state, spacing, boundary_mode, voxel_active
        )
        self.has_dirichlet_boundary = has_dirichlet_boundary
        self.array_space = space
        self.boundary_mode = boundary_mode
        self.strictly_positive_definite = strictly_positive_definite
        self.source = space
        self.target = space
        evidence: dict[str, Literal["construction"]] = {
            "self_adjoint": "construction",
            "positive_semidefinite": "construction",
        }
        if strictly_positive_definite:
            evidence["positive_definite"] = "construction"
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_definite=strictly_positive_definite,
            positive_semidefinite=True,
            evidence=evidence,
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = (
            canonical_fingerprint(
                {
                    "kind": "sparse-poisson-operator",
                    "halo_plan": state.plan.plan_id,
                    "boundary_mode": boundary_mode,
                    "shape": list(shape),
                    "dtype": spacing.dtype.name,
                }
            )
            if operator_id is None
            else operator_id
        )

    def mv(self, vector: ArrayLike, /) -> Array:
        arr = self.array_space.validate(vector)
        return _negative_laplacian_stencil(
            self.state, arr, self.spacing, self.boundary_mode, self.voxel_active
        )

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def _assemble_diagonal(self, /) -> Array:
        return self.diagonal.reshape((-1,))

    def _materialize(self, /) -> Array:
        size = self.array_space.size
        dtype = self.spacing.dtype
        basis = jnp.eye(size, dtype=dtype).reshape((size,) + self.array_space.shape)
        columns = jax.vmap(self.mv)(basis).reshape((size, size))
        return jnp.swapaxes(columns, -1, -2)


@final
class _SparseBlockSmoother(AbstractPreconditioner, NonTrainableState):
    """6-neighbor damped Jacobi or red-black Gauss-Seidel smoother on halo blocks."""

    operator: _SparsePoissonOperator
    inverse_diagonal: Array
    red_mask: Array
    smoother_kind: SparseMultigridSmoother = eqx.field(static=True)
    omega: float = eqx.field(static=True)

    def __init__(
        self,
        operator: _SparsePoissonOperator,
        /,
        *,
        smoother_kind: SparseMultigridSmoother,
        omega: float,
    ) -> None:
        self.operator = operator
        self.inverse_diagonal = jnp.reciprocal(operator.diagonal)
        bx, by, bz = operator.state.plan.block_shape
        coords = operator.state.block_coordinates.astype(jnp.int32)
        gx = (
            coords[:, 0, None, None, None] * bx
            + jnp.arange(bx, dtype=jnp.int32)[None, :, None, None]
        )
        gy = (
            coords[:, 1, None, None, None] * by
            + jnp.arange(by, dtype=jnp.int32)[None, None, :, None]
        )
        gz = (
            coords[:, 2, None, None, None] * bz
            + jnp.arange(bz, dtype=jnp.int32)[None, None, None, :]
        )
        self.red_mask = ((gx + gy + gz) & jnp.asarray(1, dtype=jnp.int32)) == jnp.asarray(
            0, dtype=jnp.int32
        )
        self.smoother_kind = smoother_kind
        self.omega = omega
        self.space = operator.source
        is_jacobi = smoother_kind == "damped-jacobi"
        evidence: dict[str, Literal["construction"]] = {
            "linear": "construction",
            "stationary": "construction",
        }
        if is_jacobi:
            evidence["self_adjoint"] = "construction"
            evidence["positive_definite"] = "construction"
        self.properties = PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=is_jacobi,
            positive_definite=is_jacobi,
            evidence=evidence,
        )
        self.preconditioner_id = canonical_fingerprint(
            {
                "kind": "sparse-block-smoother",
                "operator": operator.operator_id,
                "smoother": smoother_kind,
                "omega": omega,
            }
        )

    def apply(
        self,
        residual: ArrayLike,
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> Array:
        del iteration
        r = self.space.validate(residual)
        dtype = r.dtype
        omega = jnp.asarray(self.omega, dtype=dtype)
        inv_d = self.inverse_diagonal.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        match self.smoother_kind:
            case "damped-jacobi":
                return omega * inv_d * r
            case "red-black-gauss-seidel":
                e_red = jnp.where(self.red_mask, omega * inv_d * r, zero)
                ae_red = self.operator.mv(e_red)
                e_black = jnp.where(self.red_mask, zero, omega * inv_d * (r - ae_red))
                return jnp.where(self.red_mask, e_red, e_black)
            case unreachable:
                assert_never(unreachable)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        if not isinstance(setup_operator, AbstractLinearOperator):
            raise TypeError("setup_operator must be an AbstractLinearOperator.")
        if not self.space.compatible(setup_operator.source):
            raise ValueError("Preconditioner space must match setup operator source.")
        itemsize = self.inverse_diagonal.dtype.itemsize
        storage_bytes = (
            self.inverse_diagonal.size * itemsize
            + self.red_mask.size * self.red_mask.dtype.itemsize
        )
        return PreconditionerCostEstimate(
            component=self.preconditioner_id,
            storage_bytes=storage_bytes,
            apply_workspace_bytes_per_rhs=2 * setup_operator.source.size * itemsize,
            reason="sparse halo-block multigrid smoother",
        )


def _trilinear_prolongate_block(coarse_padded: Array, /) -> Array:
    """2x cell-centered trilinear prolongation from a 1-voxel-padded coarse patch."""
    dtype = coarse_padded.dtype
    w_near = jnp.asarray(0.75, dtype=dtype)
    w_far = jnp.asarray(0.25, dtype=dtype)
    # 1D prolongate along axis 1 (X): (C, Bx+2, By+2, Bz+2) -> (C, 2*Bx, By+2, Bz+2)
    c_mid_x = coarse_padded[:, 1:-1, :, :]
    x_even = w_near * c_mid_x + w_far * coarse_padded[:, :-2, :, :]
    x_odd = w_near * c_mid_x + w_far * coarse_padded[:, 2:, :, :]
    px = jnp.stack((x_even, x_odd), axis=2).reshape(
        (
            coarse_padded.shape[0],
            2 * c_mid_x.shape[1],
            coarse_padded.shape[2],
            coarse_padded.shape[3],
        )
    )
    # Axis 2 (Y)
    c_mid_y = px[:, :, 1:-1, :]
    y_even = w_near * c_mid_y + w_far * px[:, :, :-2, :]
    y_odd = w_near * c_mid_y + w_far * px[:, :, 2:, :]
    py = jnp.stack((y_even, y_odd), axis=3).reshape(
        (px.shape[0], px.shape[1], 2 * c_mid_y.shape[2], px.shape[3])
    )
    # Axis 3 (Z)
    c_mid_z = py[:, :, :, 1:-1]
    z_even = w_near * c_mid_z + w_far * py[:, :, :, :-2]
    z_odd = w_near * c_mid_z + w_far * py[:, :, :, 2:]
    return jnp.stack((z_even, z_odd), axis=4).reshape(
        (py.shape[0], py.shape[1], py.shape[2], 2 * c_mid_z.shape[3])
    )


def _trilinear_prolongate_block_neumann(
    coarse_padded: Array,
    coarse_active_padded: Array,
    /,
) -> Array:
    """2x cell-centered trilinear prolongation with zero-gradient reflection at inactive cells."""
    dtype = coarse_padded.dtype
    w_near = jnp.asarray(0.75, dtype=dtype)
    w_far = jnp.asarray(0.25, dtype=dtype)

    # Axis 1 (X)
    mid_x = coarse_padded[:, 1:-1, :, :]
    va_mid_x = coarse_active_padded[:, 1:-1, :, :]
    left_x = jnp.where(
        coarse_active_padded[:, :-2, :, :], coarse_padded[:, :-2, :, :], mid_x
    )
    right_x = jnp.where(
        coarse_active_padded[:, 2:, :, :], coarse_padded[:, 2:, :, :], mid_x
    )
    px = jnp.stack(
        (w_near * mid_x + w_far * left_x, w_near * mid_x + w_far * right_x), axis=2
    ).reshape(
        (
            coarse_padded.shape[0],
            2 * mid_x.shape[1],
            coarse_padded.shape[2],
            coarse_padded.shape[3],
        )
    )
    va_px = jnp.stack((va_mid_x, va_mid_x), axis=2).reshape(px.shape)

    # Axis 2 (Y)
    mid_y = px[:, :, 1:-1, :]
    va_mid_y = va_px[:, :, 1:-1, :]
    left_y = jnp.where(va_px[:, :, :-2, :], px[:, :, :-2, :], mid_y)
    right_y = jnp.where(va_px[:, :, 2:, :], px[:, :, 2:, :], mid_y)
    py = jnp.stack(
        (w_near * mid_y + w_far * left_y, w_near * mid_y + w_far * right_y), axis=3
    ).reshape((px.shape[0], px.shape[1], 2 * mid_y.shape[2], px.shape[3]))
    va_py = jnp.stack((va_mid_y, va_mid_y), axis=3).reshape(py.shape)

    # Axis 3 (Z)
    mid_z = py[:, :, :, 1:-1]
    left_z = jnp.where(va_py[:, :, :, :-2], py[:, :, :, :-2], mid_z)
    right_z = jnp.where(va_py[:, :, :, 2:], py[:, :, :, 2:], mid_z)
    return jnp.stack(
        (w_near * mid_z + w_far * left_z, w_near * mid_z + w_far * right_z), axis=4
    ).reshape((py.shape[0], py.shape[1], py.shape[2], 2 * mid_z.shape[3]))


def _trilinear_restrict_block(fine_padded: Array, /) -> Array:
    """2x cell-centered full-weighting trilinear restriction ``(1/8) P^T`` from padded fine."""
    dtype = fine_padded.dtype
    w_outer = jnp.asarray(0.125, dtype=dtype)
    w_inner = jnp.asarray(0.375, dtype=dtype)
    # Fine padded shape (C, Bf+2, Bf+2, Bf+2); interior Bf must be even.
    # Axis 1 (X): coarse cell I combines fine padded indices (2I, 2I+1, 2I+2, 2I+3)
    rx = (
        w_outer * fine_padded[:, 0:-3:2, :, :]
        + w_inner * fine_padded[:, 1:-2:2, :, :]
        + w_inner * fine_padded[:, 2:-1:2, :, :]
        + w_outer * fine_padded[:, 3::2, :, :]
    )
    # Axis 2 (Y)
    ry = (
        w_outer * rx[:, :, 0:-3:2, :]
        + w_inner * rx[:, :, 1:-2:2, :]
        + w_inner * rx[:, :, 2:-1:2, :]
        + w_outer * rx[:, :, 3::2, :]
    )
    # Axis 3 (Z)
    return (
        w_outer * ry[:, :, :, 0:-3:2]
        + w_inner * ry[:, :, :, 1:-2:2]
        + w_inner * ry[:, :, :, 2:-1:2]
        + w_outer * ry[:, :, :, 3::2]
    )


@final
class _SparseBlockProlongationOperator(AbstractLinearOperator, NonTrainableState):
    """2x trilinear prolongation between sparse halo-block levels."""

    fine_state: HaloSparseBlockTopologyState
    coarse_state: HaloSparseBlockTopologyState
    fine_voxel_active: Array
    coarse_voxel_active: Array
    fine_to_coarse_slot: Array
    fine_octant: Array
    coarse_to_fine_slots: Array
    coarse_space: ArraySpace
    fine_space: ArraySpace
    coarsening_mode: Literal["block-grid", "in-block"] = eqx.field(static=True)
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)

    def __init__(
        self,
        fine_state: HaloSparseBlockTopologyState,
        coarse_state: HaloSparseBlockTopologyState,
        fine_voxel_active: Array,
        coarse_voxel_active: Array,
        fine_to_coarse_slot: Array,
        fine_octant: Array,
        coarse_to_fine_slots: Array,
        *,
        coarsening_mode: Literal["block-grid", "in-block"],
        boundary_mode: HaloBoundaryMode,
        dtype: DTypeLike,
    ) -> None:
        coarse_shape = (coarse_state.plan.block_capacity,) + coarse_state.plan.block_shape
        fine_shape = (fine_state.plan.block_capacity,) + fine_state.plan.block_shape
        c_space = ArraySpace(coarse_shape, dtype=dtype)
        f_space = ArraySpace(fine_shape, dtype=dtype)
        self.fine_state = fine_state
        self.coarse_state = coarse_state
        self.fine_voxel_active = fine_voxel_active
        self.coarse_voxel_active = coarse_voxel_active
        self.fine_to_coarse_slot = fine_to_coarse_slot
        self.fine_octant = fine_octant
        self.coarse_to_fine_slots = coarse_to_fine_slots
        self.coarse_space = c_space
        self.fine_space = f_space
        self.coarsening_mode = coarsening_mode
        self.boundary_mode = boundary_mode
        self.source = c_space
        self.target = f_space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=True
        )
        self.batch_shape = ()
        self.operator_id = canonical_fingerprint(
            {
                "kind": "sparse-block-prolongation",
                "fine_plan": fine_state.plan.plan_id,
                "coarse_plan": coarse_state.plan.plan_id,
                "mode": coarsening_mode,
                "boundary_mode": boundary_mode,
                "dtype": jnp.dtype(dtype).name,
            }
        )

    def _prolongate(self, coarse: Array, /) -> Array:
        zero = jnp.asarray(0.0, dtype=coarse.dtype)
        c_clean = jnp.where(self.coarse_voxel_active, coarse, zero)
        pad_mode: HaloBoundaryMode = (
            "ambient" if self.boundary_mode == "zero-gradient" else self.boundary_mode
        )
        c_pad = sync_block_halos(
            self.coarse_state,
            c_clean,
            ambient_value=0.0,
            boundary_mode=pad_mode,
        )
        # Keep only 1-voxel halo around interior for trilinear stencil
        w = self.coarse_state.plan.halo_width
        if w > 1:
            trim = w - 1
            c_pad = c_pad[:, trim:-trim, trim:-trim, trim:-trim]
        if self.boundary_mode == "zero-gradient":
            va_pad = sync_block_halos(
                self.coarse_state,
                self.coarse_voxel_active,
                ambient_value=False,
                boundary_mode="ambient",
            )
            if w > 1:
                trim = w - 1
                va_pad = va_pad[:, trim:-trim, trim:-trim, trim:-trim]
            doubled = _trilinear_prolongate_block_neumann(c_pad, va_pad)
        else:
            doubled = _trilinear_prolongate_block(c_pad)
        if self.coarsening_mode == "in-block":
            return jnp.where(self.fine_voxel_active, doubled, zero)
        bx, by, bz = self.fine_state.plan.block_shape
        safe_parent = jnp.maximum(
            self.fine_to_coarse_slot, jnp.asarray(0, dtype=jnp.int32)
        )
        has_parent = (self.fine_to_coarse_slot >= 0) & self.fine_state.block_active
        parent_doubled = doubled[safe_parent]
        # Extract the octant sub-block (ox*bx : (ox+1)*bx, oy*by : ..., oz*bz : ...)
        ox = self.fine_octant[:, 0]
        oy = self.fine_octant[:, 1]
        oz = self.fine_octant[:, 2]
        idx_x = ox[:, None] * bx + jnp.arange(bx, dtype=jnp.int32)[None, :]
        idx_y = oy[:, None] * by + jnp.arange(by, dtype=jnp.int32)[None, :]
        idx_z = oz[:, None] * bz + jnp.arange(bz, dtype=jnp.int32)[None, :]
        b_idx = jnp.arange(self.fine_state.plan.block_capacity, dtype=jnp.int32)[
            :, None, None, None
        ]
        selected = parent_doubled[
            b_idx,
            idx_x[:, :, None, None],
            idx_y[:, None, :, None],
            idx_z[:, None, None, :],
        ]
        return jnp.where(
            has_parent[:, None, None, None] & self.fine_voxel_active, selected, zero
        )

    def _prolongate_transpose(self, fine: Array, /) -> Array:
        """Exact linear transpose ``P^T`` of ``_prolongate``."""
        zero_coarse = jnp.zeros(self.coarse_space.shape, dtype=fine.dtype)
        (transposed,) = jax.linear_transpose(self._prolongate, zero_coarse)(fine)
        return transposed

    def _restrict(self, fine: Array, /) -> Array:
        zero = jnp.asarray(0.0, dtype=fine.dtype)
        f_clean = jnp.where(self.fine_voxel_active, fine, zero)
        if self.boundary_mode == "zero-gradient":
            # Exact scaled transpose R = (1/8) P^T: since P preserves constants on active
            # voxels under Neumann reflection, R preserves zero-mean compatibility
            # sum_{coarse active} R(r) = (1/8) sum_{fine active} r without boundary leakage
            # and maintains exact Galerkin adjointness with P.
            return jnp.asarray(0.125, dtype=fine.dtype) * self._prolongate_transpose(
                f_clean
            )
        f_pad = sync_block_halos(
            self.fine_state,
            f_clean,
            ambient_value=0.0,
            boundary_mode=self.boundary_mode,
        )
        w = self.fine_state.plan.halo_width
        if w > 1:
            trim = w - 1
            f_pad = f_pad[:, trim:-trim, trim:-trim, trim:-trim]
        halved = _trilinear_restrict_block(f_pad)
        if self.coarsening_mode == "in-block":
            return jnp.where(self.coarse_voxel_active, halved, zero)
        # Reassemble 8 child fine blocks into each coarse block
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        octant_blocks: list[Array] = []
        for oct_idx in range(8):
            child_slot = self.coarse_to_fine_slots[:, oct_idx]
            has_child = (child_slot >= zero_i) & self.coarse_state.block_active
            safe_child = jnp.maximum(child_slot, zero_i)
            octant_blocks.append(
                jnp.where(has_child[:, None, None, None], halved[safe_child], zero)
            )
        # Order matches _OCTANT_OFFSETS: (ox, oy, oz)
        z00 = jnp.concatenate((octant_blocks[0], octant_blocks[1]), axis=3)
        z01 = jnp.concatenate((octant_blocks[2], octant_blocks[3]), axis=3)
        z10 = jnp.concatenate((octant_blocks[4], octant_blocks[5]), axis=3)
        z11 = jnp.concatenate((octant_blocks[6], octant_blocks[7]), axis=3)
        y0 = jnp.concatenate((z00, z01), axis=2)
        y1 = jnp.concatenate((z10, z11), axis=2)
        combined = jnp.concatenate((y0, y1), axis=1)
        return jnp.where(self.coarse_voxel_active, combined, zero)

    def mv(self, vector: ArrayLike, /) -> Array:
        return self._prolongate(self.coarse_space.validate(vector))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        fine = self.fine_space.validate(vector)
        if self.boundary_mode == "zero-gradient":
            return self._prolongate_transpose(fine)
        # Exact transpose of P is 8 * R for ambient/periodic trilinear transfers
        return jnp.asarray(8.0, dtype=self.coarse_space.dtype) * self._restrict(fine)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.transpose_mv(vector)

    def _materialize(self, /) -> Array:
        size = self.coarse_space.size
        basis = jnp.eye(size, dtype=self.coarse_space.dtype).reshape(
            (size,) + self.coarse_space.shape
        )
        columns = jax.vmap(self.mv)(basis).reshape((size, self.fine_space.size))
        return jnp.swapaxes(columns, -1, -2)


@final
class _SparseBlockRestrictionOperator(AbstractLinearOperator, NonTrainableState):
    """2x trilinear full-weighting restriction paired with ``_SparseBlockProlongationOperator``."""

    prolongation: _SparseBlockProlongationOperator

    def __init__(self, prolongation: _SparseBlockProlongationOperator, /) -> None:
        self.prolongation = prolongation
        self.source = prolongation.fine_space
        self.target = prolongation.coarse_space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=True
        )
        self.batch_shape = ()
        self.operator_id = canonical_fingerprint(
            {
                "kind": "sparse-block-restriction",
                "prolongation": prolongation.operator_id,
            }
        )

    def mv(self, vector: ArrayLike, /) -> Array:
        return self.prolongation._restrict(self.prolongation.fine_space.validate(vector))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        return jnp.asarray(
            0.125, dtype=self.prolongation.fine_space.dtype
        ) * self.prolongation._prolongate(self.prolongation.coarse_space.validate(vector))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.transpose_mv(vector)

    def _materialize(self, /) -> Array:
        size = self.prolongation.fine_space.size
        basis = jnp.eye(size, dtype=self.prolongation.fine_space.dtype).reshape(
            (size,) + self.prolongation.fine_space.shape
        )
        columns = jax.vmap(self.mv)(basis).reshape(
            (size, self.prolongation.coarse_space.size)
        )
        return jnp.swapaxes(columns, -1, -2)


def _coarsen_voxel_active(
    fine_voxel_active: Array,
    coarse_state: HaloSparseBlockTopologyState,
    coarse_to_fine_slots: Array,
    coarsening_mode: Literal["block-grid", "in-block"],
    /,
) -> Array:
    """2x2x2 any-pool per-voxel active mask from fine level to coarse level."""
    cap_f, bx, by, bz = fine_voxel_active.shape
    pooled = jnp.any(
        fine_voxel_active.reshape((cap_f, bx // 2, 2, by // 2, 2, bz // 2, 2)),
        axis=(2, 4, 6),
    )
    active_c = coarse_state.block_active[:, None, None, None]
    if coarsening_mode == "in-block":
        return active_c & pooled
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    false_block = jnp.zeros(
        (coarse_state.plan.block_capacity, bx // 2, by // 2, bz // 2),
        dtype=jnp.bool_,
    )
    octant_blocks: list[Array] = []
    for oct_idx in range(8):
        child_slot = coarse_to_fine_slots[:, oct_idx]
        has_child = (child_slot >= zero_i) & coarse_state.block_active
        safe_child = jnp.maximum(child_slot, zero_i)
        octant_blocks.append(
            jnp.where(has_child[:, None, None, None], pooled[safe_child], false_block)
        )
    z00 = jnp.concatenate((octant_blocks[0], octant_blocks[1]), axis=3)
    z01 = jnp.concatenate((octant_blocks[2], octant_blocks[3]), axis=3)
    z10 = jnp.concatenate((octant_blocks[4], octant_blocks[5]), axis=3)
    z11 = jnp.concatenate((octant_blocks[6], octant_blocks[7]), axis=3)
    y0 = jnp.concatenate((z00, z01), axis=2)
    y1 = jnp.concatenate((z10, z11), axis=2)
    return active_c & jnp.concatenate((y0, y1), axis=1)


def _select_coarsening_plan_layout(
    fine_plan: HaloSparseBlockTopologyPlan, /
) -> tuple[tuple[int, int, int], int, Literal["block-grid", "in-block"]] | None:
    """Choose 2x block-grid or in-block coarsening parameters, or ``None`` if uncoarsenable."""
    nx, ny, nz = fine_plan.logical_shape
    if any(n % 2 != 0 for n in (nx, ny, nz)) or min(nx, ny, nz) < 4:
        return None
    gx, gy, gz = fine_plan.block_grid_shape
    bx, by, bz = fine_plan.block_shape
    if all(g >= 2 and g % 2 == 0 for g in (gx, gy, gz)):
        coarse_grid = (gx // 2, gy // 2, gz // 2)
        coarse_cap = min(fine_plan.block_capacity, prod(coarse_grid))
        return (bx, by, bz), coarse_cap, "block-grid"
    if all(b >= 4 and b % 2 == 0 for b in (bx, by, bz)):
        return (bx // 2, by // 2, bz // 2), fine_plan.block_capacity, "in-block"
    return None


def _build_coarser_halo_plan(
    fine_plan: HaloSparseBlockTopologyPlan,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[HaloSparseBlockTopologyPlan, Literal["block-grid", "in-block"]] | None:
    """Build one 2x coarser static ``HaloSparseBlockTopologyPlan`` on host."""
    selected = _select_coarsening_plan_layout(fine_plan)
    if selected is None:
        return None
    coarse_block_shape, coarse_cap, coarsening_mode = selected
    nx, ny, nz = fine_plan.logical_shape
    fine_index_space = fine_plan.topology_plan.index_space
    lowers = [float(axis.bounds[0]) for axis in fine_index_space.structured_axes]
    uppers = [float(axis.bounds[1]) for axis in fine_index_space.structured_axes]
    coarse_logical = (nx // 2, ny // 2, nz // 2)
    periodic = fine_plan.periodic_axes
    grid_plan = TensorGridPlan(
        tuple(
            UniformCellAxisSpec(coarse_logical[a], periodic=periodic[a]) for a in range(3)
        ),
        axis_names=fine_index_space.axis_names,
    )
    coarse_index_space = grid_plan.prepare_index_space(
        jnp.asarray([lowers, uppers], dtype=jnp.float64)
    )
    coarse_topo_plan = SparseBlockTopologyPlan(
        coarse_index_space,
        coarse_block_shape,
        coarse_cap,
        layout=coarse_index_space.primary_entity_layout,
        key_ordering="row-major",
    )
    coarse_halo_plan = HaloSparseBlockTopologyPlan(
        coarse_topo_plan,
        halo_width=1,
        hysteresis_steps=fine_plan.hysteresis_steps,
        activity_threshold=fine_plan.activity_threshold,
        default_boundary_mode=boundary_mode,
    )
    return coarse_halo_plan, coarsening_mode


def _precompute_coarsening_plans(
    halo_plan: HaloSparseBlockTopologyPlan,
    boundary_mode: HaloBoundaryMode,
    max_levels: int,
    coarse_direct_max_dofs: int,
    /,
) -> tuple[
    tuple[HaloSparseBlockTopologyPlan, ...],
    tuple[Literal["block-grid", "in-block"], ...],
]:
    """Precompute the static coarse ``HaloSparseBlockTopologyPlan`` hierarchy on host."""
    plans: list[HaloSparseBlockTopologyPlan] = [halo_plan]
    modes: list[Literal["block-grid", "in-block"]] = []
    current = halo_plan
    for _ in range(max_levels - 1):
        coarsened = _build_coarser_halo_plan(current, boundary_mode)
        if coarsened is None:
            break
        coarse_plan, mode = coarsened
        plans.append(coarse_plan)
        modes.append(mode)
        current = coarse_plan
        if (
            coarse_plan.block_capacity * prod(coarse_plan.block_shape)
            <= coarse_direct_max_dofs
        ):
            break
    return tuple(plans), tuple(modes)


def _build_coarse_slot_mappings(
    fine_state: HaloSparseBlockTopologyState,
    coarse_state: HaloSparseBlockTopologyState,
    raw_coarse_coords: Array,
    coarsening_mode: Literal["block-grid", "in-block"],
    /,
) -> tuple[Array, Array, Array]:
    """Build fine-to-coarse slot, octant, and coarse-to-8-fine child slot lookup tables."""
    coarse_cap = coarse_state.plan.block_capacity
    if coarsening_mode == "in-block":
        cap = fine_state.plan.block_capacity
        f2c = jnp.where(
            fine_state.block_active,
            jnp.arange(cap, dtype=jnp.int32),
            jnp.asarray(-1, dtype=jnp.int32),
        )
        octant = jnp.zeros((cap, 3), dtype=jnp.int32)
        c2f = jnp.full((coarse_cap, 8), -1, dtype=jnp.int32)
        return f2c, octant, c2f

    coarse_keys = coarse_state.plan.topology_plan._encode_block_coordinates(
        raw_coarse_coords
    )
    f2c_lookup = coarse_state.base.groups.lookup(
        coarse_keys, valid=fine_state.block_active
    )
    f2c = jnp.where(
        f2c_lookup.supported,
        f2c_lookup.group_slots.astype(jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    fine_octant = fine_state.block_coordinates.astype(jnp.int32) & jnp.asarray(
        1, dtype=jnp.int32
    )
    oct_offsets = jnp.asarray(_OCTANT_OFFSETS, dtype=jnp.int32)
    child_coords = (
        coarse_state.block_coordinates.astype(jnp.int32)[:, None, :]
        * jnp.asarray(2, dtype=jnp.int32)
        + oct_offsets[None, :, :]
    )
    child_valid = jnp.broadcast_to(coarse_state.block_active[:, None], (coarse_cap, 8))
    child_keys = fine_state.plan.topology_plan._encode_block_coordinates(child_coords)
    c2f_lookup = fine_state.base.groups.lookup(child_keys, valid=child_valid)
    c2f = jnp.where(
        c2f_lookup.supported,
        c2f_lookup.group_slots.astype(jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    return f2c, fine_octant, c2f


def _build_coarser_halo_state(
    fine_state: HaloSparseBlockTopologyState,
    coarse_halo_plan: HaloSparseBlockTopologyPlan,
    coarsening_mode: Literal["block-grid", "in-block"],
    fine_voxel_active: Array,
    /,
) -> tuple[HaloSparseBlockTopologyState, Array, Array, Array, Array]:
    """Coarsen one 3D halo sparse block state by 2x (pure JAX, zero host sync)."""
    if coarsening_mode == "block-grid":
        raw_coarse_coords = fine_state.block_coordinates.astype(jnp.int32) >> jnp.asarray(
            1, dtype=jnp.int32
        )
    else:
        raw_coarse_coords = fine_state.block_coordinates.astype(jnp.int32)
    coarse_state = coarse_halo_plan.build_from_block_coordinates(
        raw_coarse_coords,
        fine_state.block_active,
        boundary_mode=fine_state.boundary_mode,
    )
    f2c, fine_octant, c2f = _build_coarse_slot_mappings(
        fine_state, coarse_state, raw_coarse_coords, coarsening_mode
    )
    coarse_va = _coarsen_voxel_active(
        fine_voxel_active, coarse_state, c2f, coarsening_mode
    )
    return coarse_state, coarse_va, f2c, fine_octant, c2f


def _build_coarse_solver_preconditioner(
    coarse_op: _SparsePoissonOperator,
    method: SparseCoarseSolveMethod,
    direct_max_dofs: int,
    /,
) -> AbstractPreconditioner:
    """Build coarsest-level solve via ``phydrax.linalg.LinearSolvePreconditioner``."""
    size = coarse_op.array_space.size
    use_dense = method == "dense-lu" and size <= direct_max_dofs
    if use_dense:
        matrix = coarse_op._materialize()
        # Exact rank-1 gauge stabilization when no Dirichlet boundary is present:
        # preserves zero-mean solutions A p = b to machine precision while making A + g 11^T SPD.
        active_flat = coarse_op.voxel_active.reshape((-1,))
        active_vec = active_flat.astype(matrix.dtype)
        active_count = jnp.maximum(
            jnp.sum(active_vec), jnp.asarray(1.0, dtype=matrix.dtype)
        )
        diag_scale = jnp.mean(coarse_op.diagonal)
        gauge = (diag_scale / active_count) * (active_vec[:, None] * active_vec[None, :])
        matrix = jnp.where(coarse_op.has_dirichlet_boundary, matrix, matrix + gauge)
        dense_op = DenseLinearOperator(
            matrix,
            source=coarse_op.array_space,
            target=coarse_op.array_space,
            properties=OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                },
            ),
        )
        return LinearSolvePreconditioner(dense_op, LinearSolvePolicy(DenseLU()))
    if method == "krylov-pcg" and coarse_op.strictly_positive_definite:
        jacobi = _SparseBlockSmoother(coarse_op, smoother_kind="damped-jacobi", omega=1.0)
        policy = LinearSolvePolicy(
            PCG(),
            preconditioning=PreconditioningPolicy(jacobi, side="left"),
            tolerance=TolerancePolicy(relative=1.0e-10, max_steps=max(64, size)),
        )
        return LinearSolvePreconditioner(coarse_op, policy)
    jacobi = _SparseBlockSmoother(coarse_op, smoother_kind="damped-jacobi", omega=1.0)
    policy = LinearSolvePolicy(
        GMRES(restart=min(30, max(size, 1))),
        preconditioning=PreconditioningPolicy(jacobi, side="right"),
        tolerance=TolerancePolicy(relative=1.0e-10, max_steps=max(64, size)),
    )
    return LinearSolvePreconditioner(coarse_op, policy)


def _mask_solid_wall_mac_velocity(
    state: HaloSparseBlockTopologyState,
    velocity: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> Array:
    """Enforce zero normal velocity on lower solid-wall faces bordering inactive blocks."""
    bx, by, bz = state.plan.block_shape
    zero = jnp.asarray(0.0, dtype=velocity.dtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    neighbor_slots = _resolve_neighbor_slots(state, boundary_mode)
    # Neighbor LUT indices: -x=(-1,0,0)->4, -y=(0,-1,0)->10, -z=(0,0,-1)->12
    solid_xm = (neighbor_slots[:, 4] < zero_i)[:, None, None, None] & (
        jnp.arange(bx, dtype=jnp.int32)[None, :, None, None] == zero_i
    )
    solid_ym = (neighbor_slots[:, 10] < zero_i)[:, None, None, None] & (
        jnp.arange(by, dtype=jnp.int32)[None, None, :, None] == zero_i
    )
    solid_zm = (neighbor_slots[:, 12] < zero_i)[:, None, None, None] & (
        jnp.arange(bz, dtype=jnp.int32)[None, None, None, :] == zero_i
    )
    ux = jnp.where(solid_xm, zero, velocity[..., 0])
    uy = jnp.where(solid_ym, zero, velocity[..., 1])
    uz = jnp.where(solid_zm, zero, velocity[..., 2])
    return jnp.stack((ux, uy, uz), axis=-1)


@checked
def compute_velocity_divergence(
    state: HaloSparseBlockTopologyState,
    velocity: ArrayLike,
    /,
    *,
    velocity_layout: SparseVelocityLayout = "mac-staggered",
    boundary_mode: HaloBoundaryMode | None = None,
    pressure: ArrayLike | None = None,
    dt: ArrayLike = 1.0,
    density: ArrayLike = 1.0,
) -> Array:
    """Compute physical discrete divergence ``div(u)`` on halo-padded sparse blocks."""
    layout = parse(velocity_layout, SparseVelocityLayout, "velocity_layout")
    mode = (
        state.boundary_mode
        if boundary_mode is None
        else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
    )
    vel = _validate_velocity_field(state, velocity)
    dtype = vel.dtype
    spacing = state.plan.voxel_spacing(dtype=dtype)
    hx, hy, hz = spacing[0], spacing[1], spacing[2]
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    active = state.block_active[:, None, None, None]

    match layout:
        case "mac-staggered":
            if mode == "zero-gradient":
                # Solid-wall Neumann BC: zero normal velocity on both - and + wall faces,
                # preserving exact discrete adjointness div(grad(p)) = L_neumann p.
                vel_bc = _mask_solid_wall_mac_velocity(state, vel, mode)
                u_pad = sync_block_halos(
                    state, vel_bc, ambient_value=0.0, boundary_mode="ambient"
                )
            else:
                u_pad = sync_block_halos(
                    state, vel, ambient_value=0.0, boundary_mode=mode
                )
            ux_hi = u_pad[:, sxp, sy, sz, 0]
            uy_hi = u_pad[:, sx, syp, sz, 1]
            uz_hi = u_pad[:, sx, sy, szp, 2]
            if pressure is not None and mode == "ambient":
                # Open-atmosphere upper faces bordering unallocated blocks carry
                # projected outflow flux +(dt / density) * p / h (since p_ambient = 0).
                p_arr = _validate_scalar_block_field(state, pressure, "pressure").astype(
                    dtype
                )
                dt_arr = _validate_positive_scalar(dt, "dt", dtype)
                rho_arr = _validate_positive_scalar(density, "density", dtype)
                scale = dt_arr / rho_arr
                zero_i = jnp.asarray(0, dtype=jnp.int32)
                neighbor_slots = _resolve_neighbor_slots(state, mode)
                # Neighbor LUT indices: +x=(1,0,0)->22, +y=(0,1,0)->16, +z=(0,0,1)->14
                open_x = (neighbor_slots[:, 22] < zero_i)[:, None, None, None] & (
                    jnp.arange(bx, dtype=jnp.int32)[None, :, None, None] == bx - 1
                )
                open_y = (neighbor_slots[:, 16] < zero_i)[:, None, None, None] & (
                    jnp.arange(by, dtype=jnp.int32)[None, None, :, None] == by - 1
                )
                open_z = (neighbor_slots[:, 14] < zero_i)[:, None, None, None] & (
                    jnp.arange(bz, dtype=jnp.int32)[None, None, None, :] == bz - 1
                )
                ux_hi = jnp.where(open_x, scale * p_arr / hx, ux_hi)
                uy_hi = jnp.where(open_y, scale * p_arr / hy, uy_hi)
                uz_hi = jnp.where(open_z, scale * p_arr / hz, uz_hi)
            div = (
                (ux_hi - u_pad[:, sx, sy, sz, 0]) / hx
                + (uy_hi - u_pad[:, sx, sy, sz, 1]) / hy
                + (uz_hi - u_pad[:, sx, sy, sz, 2]) / hz
            )
        case "collocated":
            u_pad = sync_block_halos(state, vel, ambient_value=0.0, boundary_mode=mode)
            two = jnp.asarray(2.0, dtype=dtype)
            div = (
                (u_pad[:, sxp, sy, sz, 0] - u_pad[:, sxm, sy, sz, 0]) / (two * hx)
                + (u_pad[:, sx, syp, sz, 1] - u_pad[:, sx, sym, sz, 1]) / (two * hy)
                + (u_pad[:, sx, sy, szp, 2] - u_pad[:, sx, sy, szm, 2]) / (two * hz)
            )
        case unreachable:
            assert_never(unreachable)
    return jnp.where(active, div, zero)


@checked
def compute_pressure_gradient(
    state: HaloSparseBlockTopologyState,
    pressure: ArrayLike,
    /,
    *,
    velocity_layout: SparseVelocityLayout = "mac-staggered",
    boundary_mode: HaloBoundaryMode | None = None,
) -> Array:
    """Compute discrete pressure gradient ``grad(p)`` at MAC faces or cell centers."""
    layout = parse(velocity_layout, SparseVelocityLayout, "velocity_layout")
    mode = (
        state.boundary_mode
        if boundary_mode is None
        else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
    )
    p = _validate_scalar_block_field(state, pressure, "pressure")
    dtype = p.dtype
    spacing = state.plan.voxel_spacing(dtype=dtype)
    hx, hy, hz = spacing[0], spacing[1], spacing[2]
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    sx, sy, sz = _interior_slice(bx, w), _interior_slice(by, w), _interior_slice(bz, w)
    sxm, sym, szm = (
        _interior_slice(bx, w, -1),
        _interior_slice(by, w, -1),
        _interior_slice(bz, w, -1),
    )
    sxp, syp, szp = (
        _interior_slice(bx, w, 1),
        _interior_slice(by, w, 1),
        _interior_slice(bz, w, 1),
    )
    p_pad = sync_block_halos(state, p, ambient_value=0.0, boundary_mode=mode)
    match layout:
        case "mac-staggered":
            gx = (p_pad[:, sx, sy, sz] - p_pad[:, sxm, sy, sz]) / hx
            gy = (p_pad[:, sx, sy, sz] - p_pad[:, sx, sym, sz]) / hy
            gz = (p_pad[:, sx, sy, sz] - p_pad[:, sx, sy, szm]) / hz
        case "collocated":
            two = jnp.asarray(2.0, dtype=dtype)
            gx = (p_pad[:, sxp, sy, sz] - p_pad[:, sxm, sy, sz]) / (two * hx)
            gy = (p_pad[:, sx, syp, sz] - p_pad[:, sx, sym, sz]) / (two * hy)
            gz = (p_pad[:, sx, sy, szp] - p_pad[:, sx, sy, szm]) / (two * hz)
        case unreachable:
            assert_never(unreachable)
    grad = jnp.stack((gx, gy, gz), axis=-1)
    active = state.block_active[:, None, None, None, None]
    return jnp.where(active, grad, jnp.asarray(0.0, dtype=dtype))


@final
class SparsePoissonResult(StrictModule):
    """Pressure solution, projected velocity, and physical divergence residual evidence."""

    pressure: Array
    projected_velocity: Array
    divergence_before: Array
    divergence_after: Array
    poisson_residual_l2: Array
    poisson_residual_linf: Array
    divergence_before_l2: Array
    divergence_after_l2: Array
    divergence_before_linf: Array
    divergence_after_linf: Array
    cycles_or_iterations: Array
    finite: Array
    converged: Array
    successful: Array
    level_count: int = eqx.field(static=True)
    hierarchy_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class SparseMultigridPoissonPlan(StrictModule, NonTrainableState):
    """Sparse multi-level multigrid Poisson projection plan over halo blocks."""

    halo_plan: HaloSparseBlockTopologyPlan
    level_plans: tuple[HaloSparseBlockTopologyPlan, ...]
    coarsening_modes: tuple[Literal["block-grid", "in-block"], ...] = eqx.field(
        static=True
    )
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    velocity_layout: SparseVelocityLayout = eqx.field(static=True)
    smoother: SparseMultigridSmoother = eqx.field(static=True)
    smoother_omega: float = eqx.field(static=True)
    pre_smoothing: int = eqx.field(static=True)
    post_smoothing: int = eqx.field(static=True)
    cycle_kind: MultigridCycleKind = eqx.field(static=True)
    outer_solver: SparsePoissonOuterSolver = eqx.field(static=True)
    coarse_method: SparseCoarseSolveMethod = eqx.field(static=True)
    max_levels: int = eqx.field(static=True)
    coarse_direct_max_dofs: int = eqx.field(static=True)
    cycles: int = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        halo_plan: HaloSparseBlockTopologyPlan,
        /,
        *,
        boundary_mode: HaloBoundaryMode | None = None,
        velocity_layout: SparseVelocityLayout = "mac-staggered",
        smoother: SparseMultigridSmoother = "red-black-gauss-seidel",
        smoother_omega: float | None = None,
        pre_smoothing: int = 2,
        post_smoothing: int = 2,
        cycle_kind: MultigridCycleKind = "v",
        outer_solver: SparsePoissonOuterSolver = "stationary-cycle",
        coarse_method: SparseCoarseSolveMethod = "dense-lu",
        max_levels: int = 5,
        coarse_direct_max_dofs: int = 128,
        cycles: int = 12,
        relative_tolerance: float = 1.0e-6,
    ) -> None:
        mode = (
            halo_plan.default_boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        layout = parse(velocity_layout, SparseVelocityLayout, "velocity_layout")
        smoother_ = parse(smoother, SparseMultigridSmoother, "smoother")
        cycle_ = parse(cycle_kind, MultigridCycleKind, "cycle_kind")
        outer_ = parse(outer_solver, SparsePoissonOuterSolver, "outer_solver")
        coarse_ = parse(coarse_method, SparseCoarseSolveMethod, "coarse_method")
        omega_default = 1.0 if smoother_ == "red-black-gauss-seidel" else (2.0 / 3.0)
        omega = omega_default if smoother_omega is None else float(smoother_omega)
        if not isfinite(omega) or not (0.0 < omega < 2.0):
            raise ValueError("smoother_omega must lie strictly between 0 and 2.")
        pre = _positive_int(pre_smoothing, "pre_smoothing", minimum=1)
        post = _positive_int(post_smoothing, "post_smoothing", minimum=1)
        max_lvl = _positive_int(max_levels, "max_levels", minimum=2)
        direct_max = _positive_int(
            coarse_direct_max_dofs, "coarse_direct_max_dofs", minimum=8
        )
        cyc = _positive_int(cycles, "cycles", minimum=1)
        rtol = _positive_float(relative_tolerance, "relative_tolerance")
        if outer_ == "pcg" and smoother_ != "damped-jacobi":
            raise ValueError(
                "outer_solver='pcg' requires a self-adjoint smoother ('damped-jacobi')."
            )
        level_plans, coarsening_modes = _precompute_coarsening_plans(
            halo_plan, mode, max_lvl, direct_max
        )

        self.halo_plan = halo_plan
        self.level_plans = level_plans
        self.coarsening_modes = coarsening_modes
        self.boundary_mode = mode
        self.velocity_layout = layout
        self.smoother = smoother_
        self.smoother_omega = omega
        self.pre_smoothing = pre
        self.post_smoothing = post
        self.cycle_kind = cycle_
        self.outer_solver = outer_
        self.coarse_method = coarse_
        self.max_levels = max_lvl
        self.coarse_direct_max_dofs = direct_max
        self.cycles = cyc
        self.relative_tolerance = rtol
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-multigrid-poisson-plan",
                "halo_plan": halo_plan.plan_id,
                "boundary_mode": mode,
                "velocity_layout": layout,
                "smoother": smoother_,
                "smoother_omega": omega,
                "pre_smoothing": pre,
                "post_smoothing": post,
                "cycle_kind": cycle_,
                "outer_solver": outer_,
                "coarse_method": coarse_,
                "max_levels": max_lvl,
                "coarse_direct_max_dofs": direct_max,
                "cycles": cyc,
                "relative_tolerance": rtol,
            }
        )

    @checked
    def prepare(
        self,
        state: HaloSparseBlockTopologyState,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> PreparedSparseMultigridPoisson:
        """Build multi-level sparse mip hierarchy and compose ``phydrax.linalg.Multigrid*``."""
        if state.plan.plan_id != self.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        return PreparedSparseMultigridPoisson(self, state, dtype=dtype)


def _coarsen_multigrid_chain(
    plan: SparseMultigridPoissonPlan,
    state: HaloSparseBlockTopologyState,
    dtype: DTypeLike,
    /,
) -> tuple[
    list[HaloSparseBlockTopologyState],
    list[Array],
    list[tuple[_SparseBlockRestrictionOperator, _SparseBlockProlongationOperator]],
]:
    """Build coarsened halo block states, voxel active masks, and transfer pairs."""
    if len(plan.level_plans) < 2:
        raise ValueError(
            "SparseMultigridPoissonPlan requires at least 2 coarsenable levels "
            "(logical axes must be even and at least 4)."
        )
    level_states: list[HaloSparseBlockTopologyState] = [state]
    fine_va = jnp.broadcast_to(
        state.block_active[:, None, None, None],
        (state.plan.block_capacity,) + state.plan.block_shape,
    )
    level_voxel_actives: list[Array] = [fine_va]
    transfers: list[
        tuple[_SparseBlockRestrictionOperator, _SparseBlockProlongationOperator]
    ] = []
    current = state
    current_va = fine_va
    for coarse_plan, mode in zip(
        plan.level_plans[1:], plan.coarsening_modes, strict=True
    ):
        coarse_state, coarse_va, f2c, fine_octant, c2f = _build_coarser_halo_state(
            current, coarse_plan, mode, current_va
        )
        prolong = _SparseBlockProlongationOperator(
            current,
            coarse_state,
            current_va,
            coarse_va,
            f2c,
            fine_octant,
            c2f,
            coarsening_mode=mode,
            boundary_mode=plan.boundary_mode,
            dtype=dtype,
        )
        transfers.append((_SparseBlockRestrictionOperator(prolong), prolong))
        level_states.append(coarse_state)
        level_voxel_actives.append(coarse_va)
        current = coarse_state
        current_va = coarse_va
    return level_states, level_voxel_actives, transfers


def _build_sparse_multigrid_levels(
    plan: SparseMultigridPoissonPlan,
    state: HaloSparseBlockTopologyState,
    dtype: DTypeLike,
    /,
) -> tuple[
    tuple[HaloSparseBlockTopologyState, ...],
    _SparsePoissonOperator,
    MultigridHierarchy,
]:
    """Build multi-level sparse states, operators, transfers, and ``MultigridHierarchy``."""
    level_states, level_voxel_actives, transfers = _coarsen_multigrid_chain(
        plan, state, dtype
    )
    level_ops: list[_SparsePoissonOperator] = []
    for idx, (lvl_state, lvl_va) in enumerate(
        zip(level_states, level_voxel_actives, strict=True)
    ):
        lvl_spacing = lvl_state.plan.voxel_spacing(dtype=dtype)
        has_dirichlet = _has_dirichlet_boundary(lvl_state, plan.boundary_mode, lvl_va)
        level_ops.append(
            _SparsePoissonOperator(
                lvl_state,
                lvl_spacing,
                plan.boundary_mode,
                lvl_va,
                has_dirichlet_boundary=has_dirichlet,
                strictly_positive_definite=_is_statically_spd(
                    lvl_state, plan.boundary_mode
                ),
                operator_id=f"{plan.plan_id}:level-{idx}",
            )
        )

    mg_levels: list[MultigridLevel] = []
    for idx in range(len(level_states) - 1):
        restrict, prolong = transfers[idx]
        smoother = _SparseBlockSmoother(
            level_ops[idx],
            smoother_kind=plan.smoother,
            omega=plan.smoother_omega,
        )
        mg_levels.append(
            MultigridLevel(
                level_ops[idx],
                smoother,
                restriction=restrict,
                prolongation=prolong,
                pre_smoothing=plan.pre_smoothing,
                post_smoothing=plan.post_smoothing,
            )
        )
    coarse_solver = _build_coarse_solver_preconditioner(
        level_ops[-1],
        plan.coarse_method,
        plan.coarse_direct_max_dofs,
    )
    mg_levels.append(
        MultigridLevel(
            level_ops[-1],
            coarse_solver,
            pre_smoothing=0,
            post_smoothing=0,
        )
    )
    can_certify_spd = (
        plan.smoother == "damped-jacobi"
        and level_ops[0].strictly_positive_definite
        and coarse_solver.properties.certifies("positive_definite")
        and coarse_solver.properties.certifies("linear")
        and coarse_solver.properties.certifies("stationary")
    )
    hierarchy_props = (
        PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "linear": "transformed",
                "stationary": "transformed",
                "self_adjoint": "asserted",
                "positive_definite": "asserted",
            },
        )
        if can_certify_spd
        else None
    )
    hierarchy = MultigridHierarchy(tuple(mg_levels), properties=hierarchy_props)
    return tuple(level_states), level_ops[0], hierarchy


@final
class PreparedSparseMultigridPoisson(StrictModule):
    """Prepared sparse multigrid Poisson solver backed by ``MultigridPreconditioner``."""

    plan: SparseMultigridPoissonPlan
    level_states: tuple[HaloSparseBlockTopologyState, ...]
    fine_operator: _SparsePoissonOperator
    hierarchy: MultigridHierarchy
    preconditioner: MultigridPreconditioner
    has_dirichlet_boundary: Array = fixed_field()
    strictly_positive_definite: bool = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: SparseMultigridPoissonPlan,
        state: HaloSparseBlockTopologyState,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        if state.plan.plan_id != plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        level_states, fine_operator, hierarchy = _build_sparse_multigrid_levels(
            plan, state, dtype
        )
        preconditioner = MultigridPreconditioner(
            hierarchy,
            cycle_policy=MultigridCyclePolicy(plan.cycle_kind),
        )
        self.plan = plan
        self.level_states = level_states
        self.fine_operator = fine_operator
        self.hierarchy = hierarchy
        self.preconditioner = preconditioner
        self.has_dirichlet_boundary = fine_operator.has_dirichlet_boundary
        self.strictly_positive_definite = fine_operator.strictly_positive_definite
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-sparse-multigrid-poisson",
                "plan": plan.plan_id,
                "hierarchy": hierarchy.hierarchy_id,
                "levels": len(level_states),
            }
        )

    @property
    def level_count(self) -> int:
        return len(self.level_states)

    def _zero_mean_active(self, field: Array, /) -> Array:
        active = self.level_states[0].block_active[:, None, None, None]
        dtype = field.dtype
        active_f = jnp.broadcast_to(active, field.shape).astype(dtype)
        count = jnp.maximum(jnp.sum(active_f), jnp.asarray(1.0, dtype=dtype))
        mean = jnp.sum(jnp.where(active, field, jnp.asarray(0.0, dtype=dtype))) / count
        return jnp.where(active, field - mean, jnp.asarray(0.0, dtype=dtype))

    def solve_pressure(
        self,
        rhs: ArrayLike,
        /,
        *,
        initial_pressure: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Solve ``(-L) p = rhs`` using ``MultigridPreconditioner`` (stationary or Krylov)."""
        fine_state = self.level_states[0]
        rhs_arr = _validate_scalar_block_field(fine_state, rhs, "rhs").astype(
            self.fine_operator.spacing.dtype
        )
        dtype = rhs_arr.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        active = fine_state.block_active[:, None, None, None]
        rhs_clean = jnp.where(active, rhs_arr, zero)
        rhs_clean = jnp.where(
            self.has_dirichlet_boundary, rhs_clean, self._zero_mean_active(rhs_clean)
        )
        p0 = (
            jnp.zeros_like(rhs_clean)
            if initial_pressure is None
            else jnp.where(
                active,
                _validate_scalar_block_field(
                    fine_state, initial_pressure, "initial_pressure"
                ).astype(dtype),
                zero,
            )
        )

        match self.plan.outer_solver:
            case "stationary-cycle":

                def cycle_body(_: Array, current_p: Array) -> Array:
                    defect = rhs_clean - self.fine_operator.mv(current_p)
                    correction = self.preconditioner.apply(defect)
                    updated = jnp.where(active, current_p + correction, zero)
                    return jnp.where(
                        self.has_dirichlet_boundary,
                        updated,
                        self._zero_mean_active(updated),
                    )

                pressure = jax.lax.fori_loop(0, self.plan.cycles, cycle_body, p0)
                iters = jnp.asarray(self.plan.cycles, dtype=jnp.int32)
            case "pcg":
                if not self.strictly_positive_definite:
                    raise ValueError(
                        "outer_solver='pcg' requires a strictly SPD Dirichlet boundary."
                    )
                policy = LinearSolvePolicy(
                    PCG(),
                    preconditioning=PreconditioningPolicy(
                        self.preconditioner, side="left"
                    ),
                    tolerance=TolerancePolicy(
                        relative=self.plan.relative_tolerance,
                        max_steps=self.plan.cycles,
                    ),
                )
                prepared_lin = prepare_linear_solve(
                    LinearSystem(self.fine_operator), policy
                )
                sol = solve_linear_system(prepared_lin, rhs_clean)
                pressure = jnp.where(active, sol.value, zero)
                iters = sol.diagnostics.iterations.astype(jnp.int32)
            case "fgmres":
                policy = LinearSolvePolicy(
                    FGMRES(restart=min(self.plan.cycles, 20)),
                    preconditioning=PreconditioningPolicy(
                        self.preconditioner, side="right"
                    ),
                    tolerance=TolerancePolicy(
                        relative=self.plan.relative_tolerance,
                        max_steps=self.plan.cycles,
                    ),
                )
                prepared_lin = prepare_linear_solve(
                    LinearSystem(self.fine_operator), policy
                )
                sol = solve_linear_system(prepared_lin, rhs_clean)
                pressure = jnp.where(active, sol.value, zero)
                pressure = jnp.where(
                    self.has_dirichlet_boundary,
                    pressure,
                    self._zero_mean_active(pressure),
                )
                iters = sol.diagnostics.iterations.astype(jnp.int32)
            case unreachable:
                assert_never(unreachable)

        residual = jnp.where(active, rhs_clean - self.fine_operator.mv(pressure), zero)
        res_l2 = safe_norm(residual.reshape((-1,)))
        res_linf = jnp.max(jnp.abs(residual))
        return pressure, res_l2, res_linf, iters

    def project_velocity(
        self,
        velocity: ArrayLike,
        /,
        *,
        target_divergence: ArrayLike | None = None,
        initial_pressure: ArrayLike | None = None,
        dt: ArrayLike = 1.0,
        density: ArrayLike = 1.0,
    ) -> SparsePoissonResult:
        """Solve sparse multigrid Poisson and project ``u <- u - (dt / density) * grad(p)``."""
        fine_state = self.level_states[0]
        vel = _validate_velocity_field(fine_state, velocity).astype(
            self.fine_operator.spacing.dtype
        )
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        dt_arr = _validate_positive_scalar(dt, "dt", dtype)
        rho_arr = _validate_positive_scalar(density, "density", dtype)
        active = fine_state.block_active[:, None, None, None]

        div_before = compute_velocity_divergence(
            fine_state,
            vel,
            velocity_layout=self.plan.velocity_layout,
            boundary_mode=self.plan.boundary_mode,
        )
        target_div = (
            jnp.zeros_like(div_before)
            if target_divergence is None
            else jnp.where(
                active,
                _validate_scalar_block_field(
                    fine_state, target_divergence, "target_divergence"
                ).astype(dtype),
                zero,
            )
        )
        # (-L) p = (density / dt) * (target_div - div_before)
        rhs = (rho_arr / dt_arr) * (target_div - div_before)
        pressure, res_l2, res_linf, iters = self.solve_pressure(
            rhs, initial_pressure=initial_pressure
        )
        grad_p = compute_pressure_gradient(
            fine_state,
            pressure,
            velocity_layout=self.plan.velocity_layout,
            boundary_mode=self.plan.boundary_mode,
        )
        projected = jnp.where(
            active[..., None],
            vel - (dt_arr / rho_arr) * grad_p,
            zero,
        )
        if (
            self.plan.boundary_mode == "zero-gradient"
            and self.plan.velocity_layout == "mac-staggered"
        ):
            projected = _mask_solid_wall_mac_velocity(
                fine_state, projected, self.plan.boundary_mode
            )
        div_after = compute_velocity_divergence(
            fine_state,
            projected,
            velocity_layout=self.plan.velocity_layout,
            boundary_mode=self.plan.boundary_mode,
            pressure=pressure,
            dt=dt_arr,
            density=rho_arr,
        )
        defect_before = jnp.where(active, div_before - target_div, zero)
        defect_after = jnp.where(active, div_after - target_div, zero)
        div_before_l2 = safe_norm(defect_before.reshape((-1,)))
        div_after_l2 = safe_norm(defect_after.reshape((-1,)))
        div_before_linf = jnp.max(jnp.abs(defect_before))
        div_after_linf = jnp.max(jnp.abs(defect_after))
        rhs_norm = safe_norm(jnp.where(active, rhs, zero).reshape((-1,)))
        tol = jnp.asarray(self.plan.relative_tolerance, dtype=dtype)
        converged = res_l2 <= tol * jnp.maximum(rhs_norm, jnp.asarray(1.0, dtype=dtype))
        finite = (
            jnp.all(jnp.isfinite(pressure))
            & jnp.all(jnp.isfinite(projected))
            & jnp.isfinite(res_l2)
            & jnp.isfinite(div_after_l2)
        )
        return SparsePoissonResult(
            pressure=pressure,
            projected_velocity=projected,
            divergence_before=div_before,
            divergence_after=div_after,
            poisson_residual_l2=res_l2,
            poisson_residual_linf=res_linf,
            divergence_before_l2=div_before_l2,
            divergence_after_l2=div_after_l2,
            divergence_before_linf=div_before_linf,
            divergence_after_linf=div_after_linf,
            cycles_or_iterations=iters,
            finite=finite,
            converged=converged,
            successful=finite & fine_state.successful,
            level_count=self.level_count,
            hierarchy_id=self.hierarchy.hierarchy_id,
            plan_id=self.plan.plan_id,
        )


# ---------------------------------------------------------------------------
# Reduced-Order Phenomenological Plume Surrogate (distinct from Cantera LowMach)
# ---------------------------------------------------------------------------


@final
class PlumeCombustionState(StrictModule):
    """4-channel ``(T, fuel, burn, smoke)`` state for the reduced-order plume surrogate."""

    temperature: Array
    fuel: Array
    burn: Array
    smoke: Array

    def as_four_channel(self, /) -> Array:
        """Stack ``(T, fuel, burn, smoke)`` into shape ``(C, Bx, By, Bz, 4)``."""
        return jnp.stack((self.temperature, self.fuel, self.burn, self.smoke), axis=-1)

    @classmethod
    def from_four_channel(cls, channels: ArrayLike, /) -> PlumeCombustionState:
        """Unstack ``(C, Bx, By, Bz, 4)`` back into ``PlumeCombustionState``."""
        arr = jnp.asarray(channels)
        if arr.ndim != 5 or arr.shape[-1] != 4:
            raise ValueError(
                f"channels must have shape (C, Bx, By, Bz, 4); got {arr.shape}."
            )
        return cls(
            temperature=arr[..., 0],
            fuel=arr[..., 1],
            burn=arr[..., 2],
            smoke=arr[..., 3],
        )


@final
class PlumeCombustionStepResult(StrictModule):
    """Updated 4-channel plume state, buoyancy forcing, expansion ``v_div``, and validity."""

    state: PlumeCombustionState
    buoyancy_acceleration: Array
    expansion_divergence: Array
    total_fuel_burned: Array
    peak_temperature: Array
    validity: ValidityReport
    finite: Array
    successful: Array
    model_fidelity: PlumeModelFidelity = eqx.field(static=True)
    scientific_capability_tag: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class PhenomenologicalPlumeCombustionPlan(StrictModule, NonTrainableState):
    """Reduced-order visual/plume 4-channel combustion surrogate.

    Explicitly capability-tagged as a reduced-order phenomenological surrogate
    distinct from ``LowMachReactingFlowPlan`` (Cantera detailed chemistry).
    Provides thermal/smoke Boussinesq buoyancy and expansion divergence ``v_div``
    feeding ``SparseMultigridPoissonPlan``.
    """

    halo_plan: HaloSparseBlockTopologyPlan
    ambient_temperature: float = eqx.field(static=True)
    ignition_temperature: float = eqx.field(static=True)
    burn_rate: float = eqx.field(static=True)
    heat_release_per_fuel: float = eqx.field(static=True)
    smoke_yield_per_fuel: float = eqx.field(static=True)
    cooling_rate: float = eqx.field(static=True)
    smoke_dissipation_rate: float = eqx.field(static=True)
    thermal_buoyancy: float = eqx.field(static=True)
    smoke_weight: float = eqx.field(static=True)
    expansion_coefficient: float = eqx.field(static=True)
    up_direction: tuple[float, float, float] = eqx.field(static=True)
    model_fidelity: PlumeModelFidelity = eqx.field(static=True)
    scientific_capability_tag: str = eqx.field(static=True)
    declared_assumptions: tuple[str, ...] = eqx.field(static=True)
    neglected_terms: tuple[str, ...] = eqx.field(static=True)
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        halo_plan: HaloSparseBlockTopologyPlan,
        /,
        *,
        ambient_temperature: float = 300.0,
        ignition_temperature: float = 450.0,
        burn_rate: float = 4.0,
        heat_release_per_fuel: float = 1200.0,
        smoke_yield_per_fuel: float = 0.8,
        cooling_rate: float = 0.35,
        smoke_dissipation_rate: float = 0.05,
        thermal_buoyancy: float = 0.02,
        smoke_weight: float = 0.5,
        expansion_coefficient: float = 1.5,
        up_direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> None:
        t_amb = _positive_float(ambient_temperature, "ambient_temperature")
        t_ign = _positive_float(ignition_temperature, "ignition_temperature")
        if t_ign < t_amb:
            raise ValueError("ignition_temperature must be >= ambient_temperature.")
        b_rate = _nonnegative_float(burn_rate, "burn_rate")
        q_heat = _nonnegative_float(heat_release_per_fuel, "heat_release_per_fuel")
        y_smoke = _nonnegative_float(smoke_yield_per_fuel, "smoke_yield_per_fuel")
        cool = _nonnegative_float(cooling_rate, "cooling_rate")
        s_diss = _nonnegative_float(smoke_dissipation_rate, "smoke_dissipation_rate")
        buoy = _nonnegative_float(thermal_buoyancy, "thermal_buoyancy")
        s_wt = _nonnegative_float(smoke_weight, "smoke_weight")
        exp_c = _nonnegative_float(expansion_coefficient, "expansion_coefficient")
        up_np = np.asarray(up_direction, dtype=np.float64)
        if up_np.shape != (3,) or not np.all(np.isfinite(up_np)):
            raise ValueError("up_direction must be a finite 3-vector.")
        up_norm = float(np.linalg.norm(up_np))
        if up_norm <= 0.0:
            raise ValueError("up_direction must have positive norm.")
        up_unit = (
            float(up_np[0] / up_norm),
            float(up_np[1] / up_norm),
            float(up_np[2] / up_norm),
        )
        self.halo_plan = halo_plan
        self.ambient_temperature = t_amb
        self.ignition_temperature = t_ign
        self.burn_rate = b_rate
        self.heat_release_per_fuel = q_heat
        self.smoke_yield_per_fuel = y_smoke
        self.cooling_rate = cool
        self.smoke_dissipation_rate = s_diss
        self.thermal_buoyancy = buoy
        self.smoke_weight = s_wt
        self.expansion_coefficient = exp_c
        self.up_direction = up_unit
        self.model_fidelity = "reduced-order-phenomenological-surrogate"
        self.scientific_capability_tag = _PLUME_CAPABILITY_TAG
        self.declared_assumptions = _PLUME_DECLARED_ASSUMPTIONS
        self.neglected_terms = _PLUME_NEGLECTED_TERMS
        self.switch_declarations = (PLUME_IGNITION_SWITCH,)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "phenomenological-plume-combustion-plan",
                "halo_plan": halo_plan.plan_id,
                "model_fidelity": self.model_fidelity,
                "capability_tag": self.scientific_capability_tag,
                "ambient_temperature": t_amb,
                "ignition_temperature": t_ign,
                "burn_rate": b_rate,
                "heat_release_per_fuel": q_heat,
                "smoke_yield_per_fuel": y_smoke,
                "cooling_rate": cool,
                "smoke_dissipation_rate": s_diss,
                "thermal_buoyancy": buoy,
                "smoke_weight": s_wt,
                "expansion_coefficient": exp_c,
                "up_direction": list(up_unit),
            }
        )

    def initial_state(self, /, *, dtype: DTypeLike = jnp.float64) -> PlumeCombustionState:
        """Allocate quiescent ambient ``(T_amb, 0, 0, 0)`` 4-channel state."""
        t = self.halo_plan.allocate_interior(
            dtype=dtype, fill_value=self.ambient_temperature
        )
        z = self.halo_plan.allocate_interior(dtype=dtype, fill_value=0.0)
        return PlumeCombustionState(temperature=t, fuel=z, burn=z, smoke=z)

    def _build_validity_report(
        self,
        min_fuel: Array,
        min_smoke: Array,
        zero: Array,
        /,
    ) -> ValidityReport:
        watch_fuel = evaluate_regime_watch(
            RegimeWatchSpec(
                "plume_fuel_nonnegative",
                "Input fuel concentration must be nonnegative",
                "ge",
                lower=0.0,
            ),
            min_fuel,
        )
        watch_smoke = evaluate_regime_watch(
            RegimeWatchSpec(
                "plume_smoke_nonnegative",
                "Input smoke concentration must be nonnegative",
                "ge",
                lower=0.0,
            ),
            min_smoke,
        )
        margin = jnp.minimum(min_fuel, min_smoke)
        reasons = reason_bits_where(
            min_fuel >= zero, _DOMAIN_REASON_PLUME_FUEL_NEGATIVE
        ) | reason_bits_where(min_smoke >= zero, _DOMAIN_REASON_PLUME_SMOKE_NEGATIVE)
        header = AdmissibilityHeader(
            margin,
            reasons,
            "phenomenological_plume_surrogate",
            f"plume-surrogate:{self.plan_id[:12]}",
        )
        return ValidityReport(
            "phenomenological_plume_surrogate",
            (watch_fuel, watch_smoke),
            header,
            declared_assumptions=self.declared_assumptions,
            neglected_terms=self.neglected_terms,
        )

    @checked
    def evaluate_step(
        self,
        topology: HaloSparseBlockTopologyState,
        plume_state: PlumeCombustionState,
        dt: ArrayLike,
        /,
    ) -> PlumeCombustionStepResult:
        """Advance local combustion, thermal/smoke buoyancy, and expansion divergence ``v_div``."""
        if topology.plan.plan_id != self.halo_plan.plan_id:
            raise ValueError("topology belongs to another HaloSparseBlockTopologyPlan.")
        temp = _validate_scalar_block_field(
            topology, plume_state.temperature, "temperature"
        )
        dtype = temp.dtype
        fuel = _validate_scalar_block_field(topology, plume_state.fuel, "fuel").astype(
            dtype
        )
        smoke = _validate_scalar_block_field(topology, plume_state.smoke, "smoke").astype(
            dtype
        )
        step = _validate_positive_scalar(dt, "dt", dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        t_amb = jnp.asarray(self.ambient_temperature, dtype=dtype)
        t_ign = jnp.asarray(self.ignition_temperature, dtype=dtype)
        active = topology.block_active[:, None, None, None]

        fuel_nonneg = jnp.maximum(fuel, zero)
        smoke_nonneg = jnp.maximum(smoke, zero)
        ignited = active & (temp >= t_ign) & (fuel_nonneg > zero)
        burn_frac = one - jnp.exp(-jnp.asarray(self.burn_rate, dtype=dtype) * step)
        burn_delta = switch_where(
            PLUME_IGNITION_SWITCH.owner,
            ignited,
            fuel_nonneg * burn_frac,
            zero,
            indicator=temp - t_ign,
        )
        burn_rate_field = burn_delta / step

        fuel_next = jnp.where(active, jnp.maximum(fuel_nonneg - burn_delta, zero), zero)
        cool_decay = jnp.exp(-jnp.asarray(self.cooling_rate, dtype=dtype) * step)
        temp_excess = (temp - t_amb) * cool_decay + (
            jnp.asarray(self.heat_release_per_fuel, dtype=dtype) * burn_delta
        )
        temp_next = jnp.where(active, t_amb + temp_excess, t_amb)
        smoke_decay = jnp.exp(
            -jnp.asarray(self.smoke_dissipation_rate, dtype=dtype) * step
        )
        smoke_next = jnp.where(
            active,
            smoke_nonneg * smoke_decay
            + jnp.asarray(self.smoke_yield_per_fuel, dtype=dtype) * burn_delta,
            zero,
        )

        buoy_scalar = (
            jnp.asarray(self.thermal_buoyancy, dtype=dtype) * (temp_next - t_amb)
            - jnp.asarray(self.smoke_weight, dtype=dtype) * smoke_next
        )
        up_vec = jnp.asarray(self.up_direction, dtype=dtype)[None, None, None, None, :]
        buoyancy_accel = jnp.where(
            active[..., None], buoy_scalar[..., None] * up_vec, zero
        )
        expansion_div = jnp.where(
            active,
            jnp.asarray(self.expansion_coefficient, dtype=dtype) * burn_rate_field,
            zero,
        )

        min_fuel = jnp.min(jnp.where(active, fuel, zero))
        min_smoke = jnp.min(jnp.where(active, smoke, zero))
        peak_temp = jnp.max(jnp.where(active, temp_next, t_amb))
        validity = self._build_validity_report(min_fuel, min_smoke, zero)
        next_state = PlumeCombustionState(
            temperature=temp_next,
            fuel=fuel_next,
            burn=jnp.where(active, burn_rate_field, zero),
            smoke=smoke_next,
        )
        finite = (
            jnp.all(jnp.isfinite(temp_next))
            & jnp.all(jnp.isfinite(fuel_next))
            & jnp.all(jnp.isfinite(smoke_next))
            & jnp.all(jnp.isfinite(buoyancy_accel))
            & jnp.all(jnp.isfinite(expansion_div))
        )
        return PlumeCombustionStepResult(
            state=next_state,
            buoyancy_acceleration=buoyancy_accel,
            expansion_divergence=expansion_div,
            total_fuel_burned=jnp.sum(burn_delta),
            peak_temperature=peak_temp,
            validity=validity,
            finite=finite,
            successful=finite & topology.successful,
            model_fidelity=self.model_fidelity,
            scientific_capability_tag=self.scientific_capability_tag,
            plan_id=self.plan_id,
        )

    @checked
    def advance_coupled_step(
        self,
        topology: HaloSparseBlockTopologyState,
        plume_state: PlumeCombustionState,
        velocity: ArrayLike,
        advection: PreparedSparseMACAdvection,
        poisson: PreparedSparseMultigridPoisson,
        dt: ArrayLike,
        /,
        *,
        vorticity_plan: SparseVorticityConfinementPlan | None = None,
        density: ArrayLike = 1.0,
    ) -> tuple[PlumeCombustionStepResult, SparsePoissonResult]:
        """Advect 4-channel plume + velocity, apply combustion/buoyancy/vorticity, and project."""
        vel = _validate_velocity_field(topology, velocity)
        step = jnp.asarray(dt, dtype=vel.dtype)
        ambient_4 = jnp.asarray(
            (self.ambient_temperature, 0.0, 0.0, 0.0), dtype=vel.dtype
        )
        adv_plume = advection.advect_scalar(
            topology,
            plume_state.as_four_channel().astype(vel.dtype),
            vel,
            step,
            ambient_value=ambient_4,
        )
        adv_vel = advection.advect_velocity(topology, vel, step)
        plume_step = self.evaluate_step(
            topology,
            PlumeCombustionState.from_four_channel(adv_plume.values),
            step,
        )
        mode = poisson.plan.boundary_mode
        match poisson.plan.velocity_layout:
            case "mac-staggered":
                buoy_delta = step * _cell_center_to_mac_force(
                    topology, plume_step.buoyancy_acceleration, mode
                )
            case "collocated":
                buoy_delta = step * plume_step.buoyancy_acceleration
            case unreachable:
                assert_never(unreachable)
        forced_vel = adv_vel.values + buoy_delta
        if vorticity_plan is not None:
            forced_vel, _ = vorticity_plan.apply_to_velocity(
                topology,
                forced_vel,
                step,
                modulation_field=plume_step.state.smoke,
                boundary_mode=mode,
            )
        poisson_res = poisson.project_velocity(
            forced_vel,
            target_divergence=plume_step.expansion_divergence,
            dt=step,
            density=density,
        )
        return plume_step, poisson_res


__all__ = [
    "ADVECTION_CLAMP_SWITCH",
    "PLUME_IGNITION_SWITCH",
    "PhenomenologicalPlumeCombustionPlan",
    "PlumeCombustionState",
    "PlumeCombustionStepResult",
    "PlumeModelFidelity",
    "PreparedSparseMACAdvection",
    "PreparedSparseMultigridPoisson",
    "SparseAdvectionSamplingMode",
    "SparseAdvectionScheme",
    "SparseCoarseSolveMethod",
    "SparseMACAdvectionPlan",
    "SparseMACAdvectionResult",
    "SparseMultigridPoissonPlan",
    "SparseMultigridSmoother",
    "SparsePoissonOuterSolver",
    "SparsePoissonResult",
    "SparseVelocityLayout",
    "SparseVorticityConfinementPlan",
    "VORTICITY_MODULATION_SWITCH",
    "VORTICITY_NORM_SWITCH",
    "VorticityConfinementResult",
    "compute_pressure_gradient",
    "compute_velocity_divergence",
]
