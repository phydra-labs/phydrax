#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable RF radio maps (path gain, RSS, SINR, RMS delay and angular spread).

Supports planar regular grids (:class:`PlanarRadioMapGrid`) and arbitrary
triangulated surface supports (:class:`MeshRadioMapSupport`), combining:

- Direct BVH-shadowed LoS with TX array precoding and differentiable orientations;
- Multi-bounce Shooting-and-Bouncing Rays (SBR) with Russian roulette and
  differentiable thin-slab Fresnel material reflection weights;
- First-order wedge diffraction over ``scene.wedges``;
- Programmable metasurface (RIS) Physical Optics reradiation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ...ein import contract
from ...geometry._path_discovery import fibonacci_sphere_directions
from ...geometry._triangle_ray import (
    intersect_triangle_rays,
    TriangleRayIntersectionStatus,
)
from ...geometry.analytic import RigidFrame
from ...geometry.analytic._superquadric import quaternion_rotation_matrix
from ...geometry.surface._model import _validate_triangle_arrays
from ...typing import (
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Int32,
    PRNGKey,
    Scalar,
    Size,
)
from ._field_replay import (
    _eval_bank_fresnel,
    _MaterialBank,
    _ris_visibility_ok,
    _segment_visibility,
    _stack_materials,
    CoherentFieldReplayPlan,
    PropagationStatus,
)
from ._materials import SPEED_OF_LIGHT_M_S
from ._scene import PropagationScene, TransceiverPlacement
from ._utd_po import evaluate_utd_edge_diffraction


class RadioMapXDim(Dim, minimum=1):
    """Number of planar radio-map grid cells along local X."""


class RadioMapYDim(Dim, minimum=1):
    """Number of planar radio-map grid cells along local Y."""


class RadioMapCellDim(Dim, minimum=1):
    """Total number of evaluation cells in a radio map."""


class RadioMapTxDim(Dim, minimum=1):
    """Number of transmitters evaluated in a radio map."""


def _normalize3(vec: Array, /) -> Array:
    norm = jnp.sqrt(
        jnp.maximum(jnp.sum(vec * vec, axis=-1, keepdims=True), jnp.asarray(1.0e-30))
    )
    return vec / norm


@final
class PlanarRadioMapGrid(StrictModule, NonTrainableState):
    """Regular 2D planar evaluation surface for differentiable radio maps."""

    __strict_contract__ = True

    center: Float64[Literal[3]]
    orientation: Float64[Literal[3], Literal[3]]
    size_xy: Float64[Literal[2]]
    cell_size_m: Float64[Literal[2]]
    cell_centers: Float64[RadioMapCellDim, Literal[3]]
    cell_normals: Float64[RadioMapCellDim, Literal[3]]
    cell_areas: Float64[RadioMapCellDim]
    num_cells_x: Size[RadioMapXDim] = eqx.field(static=True)
    num_cells_y: Size[RadioMapYDim] = eqx.field(static=True)
    cell_count: Size[RadioMapCellDim] = eqx.field(static=True)
    support_id: str = eqx.field(static=True)

    def __init__(
        self,
        center: ConvertibleToArray,
        *,
        size_xy: tuple[float, float],
        cell_size_m: tuple[float, float],
        orientation: ConvertibleToArray | None = None,
    ) -> None:
        ctr = np.asarray(center, dtype=np.float64)
        if ctr.shape != (3,) or not np.all(np.isfinite(ctr)):
            raise ValueError("center must be a finite length-3 vector.")
        sx = positive_finite_float(size_xy[0], "size_xy[0]")
        sy = positive_finite_float(size_xy[1], "size_xy[1]")
        dx = positive_finite_float(cell_size_m[0], "cell_size_m[0]")
        dy = positive_finite_float(cell_size_m[1], "cell_size_m[1]")
        ori = (
            np.eye(3, dtype=np.float64)
            if orientation is None
            else np.asarray(orientation, dtype=np.float64)
        )
        if ori.shape != (3, 3) or not np.all(np.isfinite(ori)):
            raise ValueError("orientation must be a finite (3, 3) rotation matrix.")
        frame = RigidFrame(ori, ctr)

        nx = max(1, int(round(sx / dx)))
        ny = max(1, int(round(sy / dy)))
        actual_dx = sx / float(nx)
        actual_dy = sy / float(ny)
        xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * actual_dx
        ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * actual_dy
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        local_pts = np.stack((gx.reshape(-1), gy.reshape(-1), np.zeros(nx * ny)), axis=-1)
        centers = ctr[None, :] + (ori @ local_pts.T).T
        normals = np.broadcast_to(ori[:, 2], (nx * ny, 3))
        areas = np.full((nx * ny,), actual_dx * actual_dy, dtype=np.float64)

        self.center = frame.translation
        self.orientation = frame.rotation
        self.size_xy = jnp.asarray((sx, sy), dtype=jnp.float64)
        self.cell_size_m = jnp.asarray((actual_dx, actual_dy), dtype=jnp.float64)
        self.cell_centers = jnp.asarray(centers, dtype=jnp.float64)
        self.cell_normals = jnp.asarray(normals, dtype=jnp.float64)
        self.cell_areas = jnp.asarray(areas, dtype=jnp.float64)
        self.num_cells_x = nx
        self.num_cells_y = ny
        self.cell_count = nx * ny
        self.support_id = canonical_fingerprint(
            {
                "kind": "planar-radio-map-grid",
                "center": ctr.tolist(),
                "orientation": ori.tolist(),
                "size_xy": [sx, sy],
                "nx": nx,
                "ny": ny,
            }
        )


@final
class MeshRadioMapSupport(StrictModule, NonTrainableState):
    """Arbitrary triangulated surface evaluation support for radio maps."""

    __strict_contract__ = True

    cell_centers: Float64[RadioMapCellDim, Literal[3]]
    cell_normals: Float64[RadioMapCellDim, Literal[3]]
    cell_areas: Float64[RadioMapCellDim]
    cell_count: Size[RadioMapCellDim] = eqx.field(static=True)
    support_id: str = eqx.field(static=True)

    def __init__(self, vertices: ArrayLike, triangles: ArrayLike, /) -> None:
        verts, tris = _validate_triangle_arrays(vertices, triangles)
        tri_v = verts[tris]
        cross = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
        norms = np.linalg.norm(cross, axis=-1)
        if np.any(norms <= 0.0):
            raise ValueError("MeshRadioMapSupport triangles must have positive area.")
        centers = np.mean(tri_v, axis=1)
        normals = cross / norms[:, None]
        areas = 0.5 * norms
        self.cell_centers = jnp.asarray(centers, dtype=jnp.float64)
        self.cell_normals = jnp.asarray(normals, dtype=jnp.float64)
        self.cell_areas = jnp.asarray(areas, dtype=jnp.float64)
        self.cell_count = tris.shape[0]
        self.support_id = canonical_fingerprint(
            {
                "kind": "mesh-radio-map-support",
                "arrays": array_tree_fingerprint(
                    {"centers": centers, "normals": normals, "areas": areas}
                ),
            }
        )


type RadioMapSupport = PlanarRadioMapGrid | MeshRadioMapSupport


@final
class RadioMapPlan(StrictModule, NonTrainableState):
    """Execution policy for differentiable radio-map synthesis."""

    support: RadioMapSupport
    frequency_hz: float = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    num_samples: int = eqx.field(static=True)
    include_los: bool = eqx.field(static=True)
    include_specular: bool = eqx.field(static=True)
    include_diffraction: bool = eqx.field(static=True)
    include_ris: bool = eqx.field(static=True)
    russian_roulette_depth: int = eqx.field(static=True)
    noise_power_w: float = eqx.field(static=True)
    tx_powers_w: tuple[float, ...] | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        support: RadioMapSupport,
        frequency_hz: float,
        /,
        *,
        max_depth: int = 2,
        num_samples: int = 128,
        include_los: bool = True,
        include_specular: bool = True,
        include_diffraction: bool = True,
        include_ris: bool = True,
        russian_roulette_depth: int = 1,
        noise_power_w: float = 1.0e-13,
        tx_powers_w: Sequence[float] | None = None,
    ) -> None:
        freq = positive_finite_float(frequency_hz, "frequency_hz")
        md = nonnegative_integer(max_depth, "max_depth")
        ns = positive_integer(num_samples, "num_samples")
        rrd = nonnegative_integer(russian_roulette_depth, "russian_roulette_depth")
        noise = positive_finite_float(noise_power_w, "noise_power_w")
        for fname, fval in (
            ("include_los", include_los),
            ("include_specular", include_specular),
            ("include_diffraction", include_diffraction),
            ("include_ris", include_ris),
        ):
            if not isinstance(fval, bool):
                raise TypeError(f"{fname} must be a bool.")
        powers: tuple[float, ...] | None = None
        if tx_powers_w is not None:
            powers = tuple(
                positive_finite_float(val, "tx_powers_w") for val in tx_powers_w
            )
            if not powers:
                raise ValueError("tx_powers_w must be non-empty when provided.")
        self.support = support
        self.frequency_hz = freq
        self.max_depth = md
        self.num_samples = ns
        self.include_los = include_los
        self.include_specular = include_specular
        self.include_diffraction = include_diffraction
        self.include_ris = include_ris
        self.russian_roulette_depth = rrd
        self.noise_power_w = noise
        self.tx_powers_w = powers
        self.plan_id = canonical_fingerprint(
            {
                "kind": "radio-map-plan",
                "support_id": support.support_id,
                "frequency_hz": freq,
                "max_depth": md,
                "num_samples": ns,
                "include_los": include_los,
                "include_specular": include_specular,
                "include_diffraction": include_diffraction,
                "include_ris": include_ris,
                "russian_roulette_depth": rrd,
                "noise_power_w": noise,
                "tx_powers_w": None if powers is None else list(powers),
            }
        )


@final
class RadioMapResult(StrictModule, NonTrainableState):
    """Differentiable per-TX coverage, SINR, delay-spread, and angular-spread maps."""

    __strict_contract__ = True

    path_gain: Float64[RadioMapTxDim, RadioMapCellDim]
    rss_w: Float64[RadioMapTxDim, RadioMapCellDim]
    sinr: Float64[RadioMapTxDim, RadioMapCellDim]
    mean_delay_s: Float64[RadioMapTxDim, RadioMapCellDim]
    rms_delay_spread_s: Float64[RadioMapTxDim, RadioMapCellDim]
    angular_spread_rad: Float64[RadioMapTxDim, RadioMapCellDim]
    cell_centers: Float64[RadioMapCellDim, Literal[3]]
    status: Int32[Scalar]
    tx_count: Size[RadioMapTxDim] = eqx.field(static=True)
    cell_count: Size[RadioMapCellDim] = eqx.field(static=True)


def _tx_radiated_power_gain(
    tx: TransceiverPlacement,
    dep_dirs: Array,
    precoding: Array,
    frequency_hz: float,
    /,
) -> Array:
    """Evaluate polarized TX effective directional power gain ``||sum_m w_m a_m F_m||^2``."""
    freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
    dep_local = contract("ji,...j->...i", tx.orientation, dep_dirs)
    f_loc = tx.array.evaluate_element_vectors(dep_local, freq)
    f_w = contract("ij,...mj->...mi", tx.orientation.astype(jnp.complex128), f_loc)
    sv = tx.array.steering_vector(dep_local, freq, apply_mutual_coupling=False)
    e_total = contract("m,...m,...mc->...c", precoding, sv, f_w)
    return jnp.sum(jnp.abs(e_total) ** 2, axis=-1)


def _accumulate_los_cells(
    scene: PropagationScene,
    tx: TransceiverPlacement,
    precoding: Array,
    cells: Array,
    frequency_hz: float,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Direct BVH-shadowed LoS power, delay moments, and arrival vector sum."""
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / frequency_hz, dtype=jnp.float64)
    deltas = cells - tx.position[None, :]
    dists = jnp.sqrt(jnp.maximum(jnp.sum(deltas * deltas, axis=-1), jnp.asarray(1.0e-24)))
    dirs = deltas / dists[:, None]
    visible, query_ok = _segment_visibility(scene, tx.position, cells)
    resolved = jnp.all(query_ok)
    tx_gain = _tx_radiated_power_gain(tx, dirs, precoding, frequency_hz)
    fspl = (lam / (jnp.asarray(4.0 * math.pi, dtype=jnp.float64) * dists)) ** 2
    power = jnp.where(visible, tx_gain * fspl, jnp.asarray(0.0, dtype=jnp.float64))
    delay = dists / jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    arr_dir = -dirs
    return (
        power,
        power * delay,
        power * (delay * delay),
        power[:, None] * arr_dir,
        resolved,
    )


def _accumulate_sbr_bounces(
    scene: PropagationScene,
    tx: TransceiverPlacement,
    precoding: Array,
    cells: Array,
    cell_areas: Array,
    plan: RadioMapPlan,
    bank: _MaterialBank,
    replay_cfg: CoherentFieldReplayPlan,
    key: PRNGKey | None,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Differentiable multi-bounce SBR with next-event surface-to-cell scoring & RR."""
    n_cells = cells.shape[0]
    zeros_c = jnp.zeros((n_cells,), dtype=jnp.float64)
    zeros_v = jnp.zeros((n_cells, 3), dtype=jnp.float64)
    resolved = jnp.asarray(True)
    if not plan.include_specular or plan.max_depth < 1:
        return zeros_c, zeros_c, zeros_c, zeros_v, resolved

    n_rays = plan.num_samples
    ray_dirs = fibonacci_sphere_directions(n_rays, dtype=jnp.float64)
    if key is not None:
        # A normalized isotropic Gaussian quaternion induces Haar measure on SO(3).
        q_mat = quaternion_rotation_matrix(jr.normal(key, (4,), dtype=jnp.float64))
        ray_dirs = contract("ij,rj->ri", q_mat, ray_dirs)

    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / plan.frequency_hz, dtype=jnp.float64)
    c_m_s = jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    tol = jnp.asarray(1.0e-4, dtype=jnp.float64)
    omega_ray = jnp.asarray(4.0 * math.pi / float(n_rays), dtype=jnp.float64)

    tx_gains = _tx_radiated_power_gain(tx, ray_dirs, precoding, plan.frequency_hz)
    origins = jnp.broadcast_to(tx.position[None, :], (n_rays, 3))
    dirs = ray_dirs
    weights = tx_gains
    path_len = jnp.zeros((n_rays,), dtype=jnp.float64)
    alive = jnp.ones((n_rays,), dtype=jnp.bool_)

    p_acc = zeros_c
    t1_acc = zeros_c
    t2_acc = zeros_c
    u_acc = zeros_v

    for depth in range(plan.max_depth):
        res = intersect_triangle_rays(
            scene.mesh,
            jax.lax.stop_gradient(origins),
            jax.lax.stop_gradient(dirs),
        )
        hit = alive & res.successful
        resolved &= jnp.all(
            ~alive
            | res.successful
            | (res.status == jnp.int32(TriangleRayIntersectionStatus.MISS))
        )
        hit_pts = res.intersection.points
        hit_n = res.oriented_normals
        hit_d = jnp.where(hit, res.intersection.distances, jnp.asarray(0.0))
        face_ids = jnp.clip(
            res.triangle_indices, jnp.int32(0), jnp.int32(scene.face_count - 1)
        )
        mat_ids = scene.face_material_ids[face_ids]

        # Flip normal to oppose incoming ray direction.
        dot_dn = jnp.sum(dirs * hit_n, axis=-1, keepdims=True)
        n_face = jnp.where(dot_dn <= jnp.asarray(0.0), hit_n, -hit_n)
        cos_i = jnp.clip(
            -jnp.sum(dirs * n_face, axis=-1), jnp.asarray(0.0), jnp.asarray(1.0)
        )

        r_s, r_p, _, _ = jax.vmap(
            lambda m_i, ci: _eval_bank_fresnel(bank, m_i, freq, ci, replay_cfg)
        )(mat_ids, cos_i)
        refl_power = jnp.asarray(0.5, dtype=jnp.float64) * (
            jnp.abs(r_s) ** 2 + jnp.abs(r_p) ** 2
        )

        # Next-event specular-lobe / patch scoring from struck surface points to radio-map cells.
        cum_len = path_len + hit_d
        r_refl = (
            dirs
            - jnp.asarray(2.0, dtype=jnp.float64)
            * jnp.sum(dirs * n_face, axis=-1, keepdims=True)
            * n_face
        )

        def score_cell(
            inputs: tuple[Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array]:
            cell, area = inputs
            to_cell = cell - hit_pts
            dist = jnp.sqrt(jnp.maximum(jnp.sum(to_cell * to_cell, axis=-1), 1.0e-24))
            u = to_cell / dist[:, None]
            cos_out = jnp.clip(jnp.sum(u * n_face, axis=-1), 0.0, 1.0)
            cos_lobe = jnp.clip(jnp.sum(u * r_refl, axis=-1), 0.0, 1.0)
            kernel = cos_lobe**8 * cos_out / math.pi
            total_d = cum_len + dist
            solid_angle = area / jnp.maximum(dist * dist, 1.0e-12)
            power = (
                weights * refl_power * omega_ray * kernel * jnp.minimum(solid_angle, 1.0)
            )
            power *= (lam / (4.0 * math.pi * total_d)) ** 2
            clear, query_ok = _segment_visibility(scene, hit_pts, cell)
            power = jnp.where(hit & clear, power, 0.0)
            delay = total_d / c_m_s
            return (
                jnp.sum(power),
                jnp.sum(power * delay),
                jnp.sum(power * delay * delay),
                contract("r,rd->d", power, -u),
                jnp.all(~hit | query_ok),
            )

        p, t1, t2, u, query_ok = jax.lax.map(score_cell, (cells, cell_areas))
        resolved &= jnp.all(query_ok)
        p_acc, t1_acc, t2_acc, u_acc = p_acc + p, t1_acc + t1, t2_acc + t2, u_acc + u

        # Russian roulette survival after russian_roulette_depth bounces.
        next_weights = weights * refl_power
        if key is not None and depth >= plan.russian_roulette_depth:
            survive_prob = jnp.clip(refl_power, jnp.asarray(0.05), jnp.asarray(0.95))
            rr_keep = (
                jr.uniform(jr.fold_in(key, depth + 1), (n_rays,), dtype=jnp.float64)
                < survive_prob
            )
            next_weights = jnp.where(
                rr_keep, next_weights / survive_prob, jnp.asarray(0.0)
            )
            alive = hit & rr_keep
        else:
            alive = hit

        origins = hit_pts + tol * n_face
        dirs = r_refl
        weights = next_weights
        path_len = cum_len

    return p_acc, t1_acc, t2_acc, u_acc, resolved


def _accumulate_ris_cells(
    scene: PropagationScene,
    tx: TransceiverPlacement,
    precoding: Array,
    cells: Array,
    plan: RadioMapPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Differentiable RIS PO reradiation power and delay moments into map cells."""
    n_cells = cells.shape[0]
    p_acc = jnp.zeros((n_cells,), dtype=jnp.float64)
    t1_acc = jnp.zeros((n_cells,), dtype=jnp.float64)
    t2_acc = jnp.zeros((n_cells,), dtype=jnp.float64)
    u_acc = jnp.zeros((n_cells, 3), dtype=jnp.float64)
    resolved = jnp.asarray(True)
    if not plan.include_ris or not scene.metasurfaces:
        return p_acc, t1_acc, t2_acc, u_acc, resolved

    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    c_m_s = jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    for ris in scene.metasurfaces:
        d_in = ris.center - tx.position
        r_in = jnp.sqrt(jnp.maximum(jnp.dot(d_in, d_in), jnp.asarray(1.0e-24)))
        dep = d_in / r_in
        tx_gain = _tx_radiated_power_gain(tx, dep[None, :], precoding, plan.frequency_hz)[
            0
        ]

        def _one_cell(cell_pos: Array) -> tuple[Array, Array, Array, Array]:
            dyad = ris.evaluate_po_reradiation(tx.position, cell_pos, freq)
            # Isotropic unpolarized RX cell collects average polarization power 0.5 * ||T||_F^2.
            gain_cell = (
                jnp.asarray(0.5, dtype=jnp.float64)
                * tx_gain
                * jnp.sum(jnp.abs(dyad) ** 2)
            )
            d_out = cell_pos - ris.center
            r_out = jnp.sqrt(jnp.maximum(jnp.dot(d_out, d_out), jnp.asarray(1.0e-24)))
            delay = (r_in + r_out) / c_m_s
            clear, query_ok = _ris_visibility_ok(
                scene,
                tx.position,
                cell_pos,
                ris.center,
                _normalize3(ris.orientation[:, 2]),
            )
            return jnp.where(clear, gain_cell, 0.0), delay, -(d_out / r_out), query_ok

        p_c, d_c, u_c, query_ok = jax.lax.map(_one_cell, cells)
        resolved &= jnp.all(query_ok)
        p_acc = p_acc + p_c
        t1_acc = t1_acc + p_c * d_c
        t2_acc = t2_acc + p_c * d_c * d_c
        u_acc = u_acc + p_c[:, None] * u_c
    return p_acc, t1_acc, t2_acc, u_acc, resolved


def _accumulate_diffraction_cells(
    scene: PropagationScene,
    tx: TransceiverPlacement,
    precoding: Array,
    cells: Array,
    plan: RadioMapPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """First-order Keller-point wedge diffraction contribution to map cells."""
    n_cells = cells.shape[0]
    zeros_c = jnp.zeros((n_cells,), dtype=jnp.float64)
    zeros_v = jnp.zeros((n_cells, 3), dtype=jnp.float64)
    if not plan.include_diffraction or scene.wedges.edge_count == 0:
        return zeros_c, zeros_c, zeros_c, zeros_v, jnp.asarray(True)

    w = scene.wedges
    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / plan.frequency_hz, dtype=jnp.float64)
    c_m_s = jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)

    def _one_cell(cell_pos: Array) -> tuple[Array, Array, Array, Array, Array]:
        rel_tx = tx.position[None, :] - w.edge_start
        rel_rx = cell_pos[None, :] - w.edge_start
        z_tx = jnp.sum(rel_tx * w.edge_axis, axis=-1)
        z_rx = jnp.sum(rel_rx * w.edge_axis, axis=-1)
        r_tx = jnp.sqrt(
            jnp.maximum(
                jnp.sum((rel_tx - z_tx[:, None] * w.edge_axis) ** 2, axis=-1),
                jnp.asarray(1.0e-24),
            )
        )
        r_rx = jnp.sqrt(
            jnp.maximum(
                jnp.sum((rel_rx - z_rx[:, None] * w.edge_axis) ** 2, axis=-1),
                jnp.asarray(1.0e-24),
            )
        )
        z_star = (r_rx * z_tx + r_tx * z_rx) / (r_tx + r_rx)
        on_seg = (z_star >= jnp.asarray(0.0)) & (z_star <= w.edge_length)
        p_d = w.edge_start + jnp.clip(z_star, 0.0, w.edge_length)[:, None] * w.edge_axis
        v_in = p_d - tx.position[None, :]
        v_out = cell_pos[None, :] - p_d
        s_p = jnp.sqrt(jnp.maximum(jnp.sum(v_in * v_in, axis=-1), jnp.asarray(1.0e-24)))
        s_d = jnp.sqrt(jnp.maximum(jnp.sum(v_out * v_out, axis=-1), jnp.asarray(1.0e-24)))
        d_in = v_in / s_p[:, None]
        d_out = v_out / s_d[:, None]
        utd = evaluate_utd_edge_diffraction(
            d_in,
            d_out,
            w.edge_axis,
            w.normal_zero,
            w.exterior_wedge_factor,
            s_p,
            s_d,
            jnp.broadcast_to(freq, (w.edge_count,)),
            formulation="weight-free",
        )
        tx_g = _tx_radiated_power_gain(tx, d_in, precoding, plan.frequency_hz)
        coeff_pow = jnp.asarray(0.5, dtype=jnp.float64) * (
            jnp.abs(utd.d_soft) ** 2 + jnp.abs(utd.d_hard) ** 2
        )
        inbound, resolved_in = _segment_visibility(scene, tx.position, p_d)
        outbound, resolved_out = _segment_visibility(scene, p_d, cell_pos)
        pow_e = jnp.where(
            on_seg & inbound & outbound,
            tx_g * coeff_pow * ((lam / jnp.asarray(4.0 * math.pi)) * utd.spreading) ** 2,
            jnp.asarray(0.0, dtype=jnp.float64),
        )
        delay_e = (s_p + s_d) / c_m_s
        return (
            jnp.sum(pow_e),
            jnp.sum(pow_e * delay_e),
            jnp.sum(pow_e * delay_e * delay_e),
            contract("e,ec->c", pow_e, -d_out),
            jnp.all(~on_seg | (resolved_in & resolved_out)),
        )

    p, t1, t2, u, query_ok = jax.lax.map(_one_cell, cells)
    return p, t1, t2, u, jnp.all(query_ok)


@checked
def compute_radio_map(
    scene: PropagationScene,
    plan: RadioMapPlan,
    /,
    *,
    tx_precoding: Sequence[ArrayLike] | None = None,
    tx_orientations: Sequence[ArrayLike] | None = None,
    key: PRNGKey | None = None,
) -> RadioMapResult:
    """Compute differentiable coverage, RSS, SINR, delay spread, and angular spread maps."""
    n_tx = len(scene.transmitters)
    if n_tx < 1:
        raise ValueError("PropagationScene must contain at least one transmitter.")
    if tx_precoding is not None and len(tx_precoding) != n_tx:
        raise ValueError(
            f"tx_precoding must have length {n_tx}; got {len(tx_precoding)}."
        )
    if tx_orientations is not None and len(tx_orientations) != n_tx:
        raise ValueError(
            f"tx_orientations must have length {n_tx}; got {len(tx_orientations)}."
        )
    if plan.tx_powers_w is not None and len(plan.tx_powers_w) != n_tx:
        raise ValueError(
            f"plan.tx_powers_w must have length {n_tx}; got {len(plan.tx_powers_w)}."
        )

    cells = plan.support.cell_centers
    cell_areas = plan.support.cell_areas
    bank = _stack_materials(scene.materials)
    replay_cfg = CoherentFieldReplayPlan(plan.frequency_hz)

    pg_rows: list[Array] = []
    md_rows: list[Array] = []
    ds_rows: list[Array] = []
    as_rows: list[Array] = []
    tx_keys = [None] * n_tx if key is None else list(jr.split(key, n_tx))
    resolved = jnp.asarray(True)

    for idx, base_tx in enumerate(scene.transmitters):
        tx = (
            base_tx
            if tx_orientations is None
            else TransceiverPlacement(
                base_tx.name,
                base_tx.position,
                base_tx.array,
                orientation=tx_orientations[idx],
                velocity=base_tx.velocity,
                timeline=base_tx.timeline,
            )
        )
        n_el = tx.array.num_elements
        if tx_precoding is None:
            w = jnp.full(
                (n_el,),
                1.0 / math.sqrt(float(n_el)),
                dtype=jnp.complex128,
            )
        else:
            w = jnp.asarray(tx_precoding[idx], dtype=jnp.complex128)
            if w.shape != (n_el,):
                raise ValueError(
                    f"tx_precoding[{idx}] must have shape ({n_el},); got {w.shape}."
                )

        p_tot = jnp.zeros((plan.support.cell_count,), dtype=jnp.float64)
        t1_tot = jnp.zeros_like(p_tot)
        t2_tot = jnp.zeros_like(p_tot)
        u_tot = jnp.zeros((plan.support.cell_count, 3), dtype=jnp.float64)

        if plan.include_los:
            p_l, t1_l, t2_l, u_l, los_ok = _accumulate_los_cells(
                scene, tx, w, cells, plan.frequency_hz
            )
            resolved &= los_ok
            p_tot, t1_tot, t2_tot, u_tot = (
                p_tot + p_l,
                t1_tot + t1_l,
                t2_tot + t2_l,
                u_tot + u_l,
            )
        p_s, t1_s, t2_s, u_s, sbr_ok = _accumulate_sbr_bounces(
            scene, tx, w, cells, cell_areas, plan, bank, replay_cfg, tx_keys[idx]
        )
        resolved &= sbr_ok
        p_r, t1_r, t2_r, u_r, ris_ok = _accumulate_ris_cells(scene, tx, w, cells, plan)
        p_d, t1_d, t2_d, u_d, diff_ok = _accumulate_diffraction_cells(
            scene, tx, w, cells, plan
        )
        resolved &= ris_ok & diff_ok
        p_tot = p_tot + p_s + p_r + p_d
        t1_tot = t1_tot + t1_s + t1_r + t1_d
        t2_tot = t2_tot + t2_s + t2_r + t2_d
        u_tot = u_tot + u_s + u_r + u_d

        zero = jnp.asarray(0.0, dtype=jnp.float64)
        pos = p_tot > jnp.asarray(1.0e-30, dtype=jnp.float64)
        safe_p = jnp.where(pos, p_tot, jnp.asarray(1.0, dtype=jnp.float64))
        mean_tau = jnp.where(pos, t1_tot / safe_p, zero)
        var_tau = jnp.maximum(
            jnp.where(pos, t2_tot / safe_p - mean_tau * mean_tau, zero), zero
        )
        rms_tau = jnp.where(
            var_tau > zero,
            jnp.sqrt(jnp.maximum(var_tau, jnp.asarray(1.0e-30))),
            zero,
        )
        mean_vec = jnp.where(pos[:, None], u_tot / safe_p[:, None], zero)
        r_len = jnp.clip(
            jnp.sqrt(jnp.maximum(jnp.sum(mean_vec * mean_vec, axis=-1), zero)),
            zero,
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        ang_var = jnp.maximum(jnp.asarray(2.0, dtype=jnp.float64) * (1.0 - r_len), zero)
        ang_spread = jnp.where(
            pos & (ang_var > zero),
            jnp.sqrt(jnp.maximum(ang_var, jnp.asarray(1.0e-30))),
            zero,
        )
        pg_rows.append(p_tot)
        md_rows.append(mean_tau)
        ds_rows.append(rms_tau)
        as_rows.append(ang_spread)

    path_gain = jnp.stack(pg_rows, axis=0)
    mean_delay = jnp.stack(md_rows, axis=0)
    rms_delay = jnp.stack(ds_rows, axis=0)
    ang_spread_all = jnp.stack(as_rows, axis=0)

    tx_pow = jnp.asarray(
        (1.0,) * n_tx if plan.tx_powers_w is None else plan.tx_powers_w, dtype=jnp.float64
    )
    rss = path_gain * tx_pow[:, None]
    total_rss = jnp.sum(rss, axis=0, keepdims=True)
    interf_noise = (total_rss - rss) + jnp.asarray(plan.noise_power_w, dtype=jnp.float64)
    sinr = rss / jnp.maximum(interf_noise, jnp.asarray(1.0e-30, dtype=jnp.float64))
    finite = jnp.all(jnp.isfinite(path_gain)) & jnp.all(jnp.isfinite(sinr))
    status = jnp.where(
        finite,
        jnp.where(
            resolved,
            jnp.int32(PropagationStatus.SUCCESS),
            jnp.int32(PropagationStatus.RAY_QUERY_FAILED),
        ),
        jnp.int32(int(PropagationStatus.NONFINITE)),
    )
    return RadioMapResult(
        path_gain=path_gain,
        rss_w=rss,
        sinr=sinr,
        mean_delay_s=mean_delay,
        rms_delay_spread_s=rms_delay,
        angular_spread_rad=ang_spread_all,
        cell_centers=cells,
        status=status,
        tx_count=n_tx,
        cell_count=plan.support.cell_count,
    )


__all__ = [
    "MeshRadioMapSupport",
    "PlanarRadioMapGrid",
    "RadioMapCellDim",
    "RadioMapPlan",
    "RadioMapResult",
    "RadioMapSupport",
    "RadioMapTxDim",
    "RadioMapXDim",
    "RadioMapYDim",
    "compute_radio_map",
]
