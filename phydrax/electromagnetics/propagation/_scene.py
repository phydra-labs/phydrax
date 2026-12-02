#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Electromagnetic propagation scene composition and transceiver kinematics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState
from ...geometry._frame_timeline import PreparedFrameTransformTimeline
from ...geometry._scene_query import PreparedSceneQuery, SceneActorVelocities
from ...geometry._surface_hash import (
    encode_octahedral_morton_hash,
    SpatialSurfaceHashConfig,
)
from ...geometry._triangle_ray import (
    prepare_triangle_ray_query,
    PreparedTriangleRayQuery,
    TriangleRayQueryPlan,
)
from ...geometry._wedges import (
    extract_wedge_topology,
    WedgeExtractionPolicy,
    WedgeTopology,
)
from ...typing import checked, ConvertibleToArray, Dim, Float64, Int32, Size, UInt64
from ._antennas import AntennaArray
from ._materials import CanopyVegetationMaterial, RFMaterialSpec
from ._ris import ProgrammableMetasurface


class SceneFaceDim(Dim, minimum=1):
    """Number of triangular surface facets in a propagation scene."""


def euler_rotation_matrix(
    azimuth_rad: ArrayLike,
    downtilt_rad: ArrayLike = 0.0,
    roll_rad: ArrayLike = 0.0,
    /,
) -> Array:
    """Build differentiable 3x3 world-from-local rotation ``R_z(az) R_y(tilt) R_x(roll)``.

    Positive ``downtilt_rad`` pitches boresight ``+x`` downward toward ``-z``.
    """
    az = jnp.asarray(azimuth_rad, dtype=jnp.float64)
    tilt = jnp.asarray(downtilt_rad, dtype=jnp.float64)
    roll = jnp.asarray(roll_rad, dtype=jnp.float64)
    ca, sa = jnp.cos(az), jnp.sin(az)
    ct, st = jnp.cos(tilt), jnp.sin(tilt)
    cr, sr = jnp.cos(roll), jnp.sin(roll)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)

    rz = jnp.stack(
        (
            jnp.stack((ca, -sa, zero), axis=-1),
            jnp.stack((sa, ca, zero), axis=-1),
            jnp.stack((zero, zero, one), axis=-1),
        ),
        axis=-2,
    )
    # R_y(tilt) sends +x -> (cos(tilt), 0, -sin(tilt)), tilting boresight downward.
    ry = jnp.stack(
        (
            jnp.stack((ct, zero, st), axis=-1),
            jnp.stack((zero, one, zero), axis=-1),
            jnp.stack((-st, zero, ct), axis=-1),
        ),
        axis=-2,
    )
    rx = jnp.stack(
        (
            jnp.stack((one, zero, zero), axis=-1),
            jnp.stack((zero, cr, -sr), axis=-1),
            jnp.stack((zero, sr, cr), axis=-1),
        ),
        axis=-2,
    )
    return rz @ ry @ rx


@final
class TransceiverPlacement(StrictModule, NonTrainableState):
    """Placed antenna array with position, orientation, velocity, and optional timeline."""

    __strict_contract__ = True

    position: Float64[Literal[3]]
    orientation: Float64[Literal[3], Literal[3]]
    velocity: Float64[Literal[3]]
    array: AntennaArray
    timeline: PreparedFrameTransformTimeline | None
    name: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        name: str,
        position: ConvertibleToArray,
        array: AntennaArray,
        /,
        *,
        orientation: ConvertibleToArray | None = None,
        velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        timeline: PreparedFrameTransformTimeline | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        pos = jnp.asarray(position, dtype=jnp.float64)
        if pos.shape != (3,):
            raise ValueError("position must have shape (3,).")
        ori = (
            jnp.eye(3, dtype=jnp.float64)
            if orientation is None
            else jnp.asarray(orientation, dtype=jnp.float64)
        )
        if ori.shape != (3, 3):
            raise ValueError("orientation must have shape (3, 3).")
        vel = jnp.asarray(velocity, dtype=jnp.float64)
        if vel.shape != (3,):
            raise ValueError("velocity must have shape (3,).")
        self.position = pos
        self.orientation = ori
        self.velocity = vel
        self.array = array
        self.timeline = timeline
        self.name = name.strip()

    @classmethod
    def from_euler_angles(
        cls,
        name: str,
        position: ConvertibleToArray,
        array: AntennaArray,
        /,
        *,
        azimuth_rad: ArrayLike = 0.0,
        downtilt_rad: ArrayLike = 0.0,
        roll_rad: ArrayLike = 0.0,
        velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        timeline: PreparedFrameTransformTimeline | None = None,
    ) -> TransceiverPlacement:
        """Create placement oriented by ``(azimuth_rad, downtilt_rad, roll_rad)``."""
        return cls(
            name,
            position,
            array,
            orientation=euler_rotation_matrix(azimuth_rad, downtilt_rad, roll_rad),
            velocity=velocity,
            timeline=timeline,
        )

    def with_euler_orientation(
        self,
        azimuth_rad: ArrayLike,
        downtilt_rad: ArrayLike = 0.0,
        roll_rad: ArrayLike = 0.0,
        /,
    ) -> TransceiverPlacement:
        """Return a new placement with differentiable Euler orientation."""
        return TransceiverPlacement(
            self.name,
            self.position,
            self.array,
            orientation=euler_rotation_matrix(azimuth_rad, downtilt_rad, roll_rad),
            velocity=self.velocity,
            timeline=self.timeline,
        )

    def world_element_positions(self) -> Array:
        """Return world 3D phase centers of all array elements ``(num_elements, 3)``."""
        return (
            self.position[None, :] + (self.orientation @ self.array.element_positions.T).T
        )

    def at_time(
        self, time_s: ArrayLike, /, *, allow_extrapolation: bool = False
    ) -> TransceiverPlacement:
        """Evaluate kinematic pose and velocity at ``time_s``."""
        if self.timeline is not None:
            rot, trans, lin_v, _, _ = self.timeline.evaluate_kinematics(
                time_s, allow_extrapolation=allow_extrapolation
            )
            return TransceiverPlacement(
                self.name,
                trans.astype(jnp.float64),
                self.array,
                orientation=rot.astype(jnp.float64),
                velocity=lin_v.astype(jnp.float64),
                timeline=self.timeline,
            )
        t = jnp.asarray(time_s, dtype=jnp.float64)
        return TransceiverPlacement(
            self.name,
            self.position + self.velocity * t,
            self.array,
            orientation=self.orientation,
            velocity=self.velocity,
            timeline=None,
        )


def _compute_default_surface_hashes(
    triangle_vertices: Array,
    hash_config: SpatialSurfaceHashConfig,
    /,
) -> Array:
    """Hash each triangle centroid's spherical direction around scene center."""
    tri_v = np.asarray(triangle_vertices, dtype=np.float64)
    centroids = np.mean(tri_v, axis=1)
    origin = np.mean(centroids, axis=0, keepdims=True)
    rel = centroids - origin
    norms = np.linalg.norm(rel, axis=1, keepdims=True)
    unit = rel / np.where(norms > 1.0e-12, norms, 1.0)
    lat = np.arcsin(np.clip(unit[:, 2], -1.0, 1.0))
    lon = np.arctan2(unit[:, 1], unit[:, 0])
    return encode_octahedral_morton_hash(lat, lon, config=hash_config)


def _validate_tuple_members[T](
    items: Sequence[T], cls_type: type[T], name: str, /
) -> tuple[T, ...]:
    out = tuple(items)
    for item in out:
        if not isinstance(item, cls_type):
            raise TypeError(
                f"{name} entries must be {cls_type.__name__}; got {type(item).__name__}."
            )
    return out


def _face_ids(
    values: ArrayLike, name: str, count: int, lower: int, upper: int, /
) -> np.ndarray:
    ids = np.asarray(values)
    if ids.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},); got {ids.shape}.")
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"{name} must contain integer IDs.")
    if np.any(ids < lower) or np.any(ids > upper):
        raise ValueError(f"{name} entries must lie in [{lower}, {upper}].")
    return ids.astype(np.int32, copy=False)


@final
class PropagationScene(StrictModule):
    """Composable differentiable EM propagation scene.

    Neutral container: geometry, BVH, wedges, and surface hashes are marked
    ``fixed_field()`` while ``materials``, ``canopies``, and ``metasurfaces``
    remain trainable ``ParameterOwner`` subtrees for ``phydrax.optim`` and
    ``phydrax.uq``.
    """

    __strict_contract__ = True

    mesh: PreparedTriangleRayQuery = fixed_field()
    wedges: WedgeTopology = fixed_field()
    materials: tuple[RFMaterialSpec, ...]
    face_material_ids: Int32[SceneFaceDim] = fixed_field()
    face_surface_hashes: UInt64[SceneFaceDim] = fixed_field()
    face_object_ids: Int32[SceneFaceDim] = fixed_field()
    canopy_face_ids: Int32[SceneFaceDim] = fixed_field()
    canopies: tuple[CanopyVegetationMaterial, ...]
    metasurfaces: tuple[ProgrammableMetasurface, ...]
    transmitters: tuple[TransceiverPlacement, ...] = fixed_field()
    receivers: tuple[TransceiverPlacement, ...] = fixed_field()
    scene_query: PreparedSceneQuery | None = fixed_field()
    actor_velocities: SceneActorVelocities | None = fixed_field()
    face_count: Size[SceneFaceDim] = eqx.field(static=True)
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    scene_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        mesh: PreparedTriangleRayQuery,
        wedges: WedgeTopology,
        materials: Sequence[RFMaterialSpec],
        face_material_ids: ArrayLike,
        /,
        *,
        face_surface_hashes: ArrayLike | None = None,
        face_object_ids: ArrayLike | None = None,
        canopies: Sequence[CanopyVegetationMaterial] = (),
        canopy_face_ids: ArrayLike | None = None,
        metasurfaces: Sequence[ProgrammableMetasurface] = (),
        transmitters: Sequence[TransceiverPlacement] = (),
        receivers: Sequence[TransceiverPlacement] = (),
        scene_query: PreparedSceneQuery | None = None,
        actor_velocities: SceneActorVelocities | None = None,
        coordinate_contract: SpatialCoordinateContract | None = None,
        hash_config: SpatialSurfaceHashConfig | None = None,
    ) -> None:
        mats = _validate_tuple_members(materials, RFMaterialSpec, "materials")
        if not mats:
            raise ValueError("PropagationScene requires at least one RFMaterialSpec.")
        cans = _validate_tuple_members(canopies, CanopyVegetationMaterial, "canopies")
        riss = _validate_tuple_members(
            metasurfaces, ProgrammableMetasurface, "metasurfaces"
        )
        txs = _validate_tuple_members(transmitters, TransceiverPlacement, "transmitters")
        rxs = _validate_tuple_members(receivers, TransceiverPlacement, "receivers")

        n_faces = mesh.triangle_count
        mat_ids = _face_ids(
            face_material_ids, "face_material_ids", n_faces, 0, len(mats) - 1
        )

        if face_object_ids is None:
            obj_ids = np.asarray(mesh.entity_ids, dtype=np.int32)
        else:
            obj_ids = _face_ids(
                face_object_ids, "face_object_ids", n_faces, 0, np.iinfo(np.int32).max
            )

        if canopy_face_ids is None:
            can_ids = np.full((n_faces,), -1, dtype=np.int32)
        else:
            can_ids = _face_ids(
                canopy_face_ids, "canopy_face_ids", n_faces, -1, len(cans) - 1
            )

        if face_surface_hashes is None:
            cfg = SpatialSurfaceHashConfig() if hash_config is None else hash_config
            hashes_arr = _compute_default_surface_hashes(
                mesh.reference_geometry.triangle_vertices, cfg
            )
            hashes_host = np.asarray(hashes_arr, dtype=np.uint64)
        else:
            hashes_host = np.asarray(face_surface_hashes)
            if hashes_host.shape != (n_faces,):
                raise ValueError(
                    f"face_surface_hashes must have shape ({n_faces},); got {hashes_host.shape}."
                )
            if not np.issubdtype(hashes_host.dtype, np.integer):
                raise TypeError("face_surface_hashes must contain integer hashes.")
            if np.any(hashes_host < 0):
                raise ValueError("face_surface_hashes must be unsigned.")
            hashes_host = hashes_host.astype(np.uint64, copy=False)
            hashes_arr = jnp.asarray(hashes_host, dtype=jnp.uint64)

        contract_ = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        self.mesh = mesh
        self.wedges = wedges
        self.materials = mats
        self.face_material_ids = jnp.asarray(mat_ids, dtype=jnp.int32)
        self.face_surface_hashes = hashes_arr
        self.face_object_ids = jnp.asarray(obj_ids, dtype=jnp.int32)
        self.canopy_face_ids = jnp.asarray(can_ids, dtype=jnp.int32)
        self.canopies = cans
        self.metasurfaces = riss
        self.transmitters = txs
        self.receivers = rxs
        self.scene_query = scene_query
        self.actor_velocities = actor_velocities
        self.face_count = n_faces
        self.coordinate_contract = contract_
        self.scene_id = canonical_fingerprint(
            {
                "kind": "propagation-scene",
                "mesh_id": mesh.prepared_id,
                "wedges_id": wedges.topology_id,
                "material_names": [m.name for m in mats],
                "canopy_names": [c.name for c in cans],
                "ris_names": [r.name for r in riss],
                "tx_names": [t.name for t in txs],
                "rx_names": [r.name for r in rxs],
                "coordinate_id": contract_.spatial_id,
                "bindings": array_tree_fingerprint(
                    {
                        "mat": mat_ids,
                        "obj": obj_ids,
                        "hash": hashes_host,
                        **({"canopy": can_ids} if cans else {}),
                    }
                ),
            }
        )

    def with_materials(self, materials: Sequence[RFMaterialSpec], /) -> PropagationScene:
        """Return a new scene carrying updated trainable ``materials``."""
        return eqx.tree_at(lambda s: s.materials, self, tuple(materials))

    def with_metasurfaces(
        self, metasurfaces: Sequence[ProgrammableMetasurface], /
    ) -> PropagationScene:
        """Return a new scene carrying updated trainable ``metasurfaces``."""
        return eqx.tree_at(lambda s: s.metasurfaces, self, tuple(metasurfaces))


@checked
def build_propagation_scene(
    vertices: ArrayLike,
    triangles: ArrayLike,
    materials: Sequence[RFMaterialSpec],
    face_material_ids: ArrayLike | None = None,
    /,
    *,
    face_object_ids: ArrayLike | None = None,
    face_surface_hashes: ArrayLike | None = None,
    wedge_policy: WedgeExtractionPolicy | None = None,
    canopies: Sequence[CanopyVegetationMaterial] = (),
    canopy_face_ids: ArrayLike | None = None,
    metasurfaces: Sequence[ProgrammableMetasurface] = (),
    transmitters: Sequence[TransceiverPlacement] = (),
    receivers: Sequence[TransceiverPlacement] = (),
    scene_query: PreparedSceneQuery | None = None,
    actor_velocities: SceneActorVelocities | None = None,
    coordinate_contract: SpatialCoordinateContract | None = None,
    hash_config: SpatialSurfaceHashConfig | None = None,
) -> PropagationScene:
    """Prepare triangle BVH, extract diffraction wedges, and build ``PropagationScene``."""
    tris = np.asarray(triangles)
    if tris.ndim != 2 or tris.shape[1:] != (3,):
        raise ValueError("triangles must have shape (n_faces, 3).")
    n_faces = tris.shape[0]
    mat_ids = (
        np.zeros((n_faces,), dtype=np.int32)
        if face_material_ids is None
        else _face_ids(
            face_material_ids, "face_material_ids", n_faces, 0, len(materials) - 1
        )
    )
    obj_ids = (
        np.zeros((n_faces,), dtype=np.int32)
        if face_object_ids is None
        else np.asarray(face_object_ids)
    )
    ray_plan = TriangleRayQueryPlan(
        vertices,
        tris,
        entity_ids=obj_ids,
        acceleration="bvh",
    )
    prepared_mesh = prepare_triangle_ray_query(ray_plan)
    wedges, _ = extract_wedge_topology(
        vertices,
        tris,
        policy=wedge_policy,
        face_material_ids=mat_ids,
        face_object_ids=obj_ids,
    )
    return PropagationScene(
        prepared_mesh,
        wedges,
        materials,
        mat_ids,
        face_surface_hashes=face_surface_hashes,
        face_object_ids=obj_ids,
        canopies=canopies,
        canopy_face_ids=canopy_face_ids,
        metasurfaces=metasurfaces,
        transmitters=transmitters,
        receivers=receivers,
        scene_query=scene_query,
        actor_velocities=actor_velocities,
        coordinate_contract=coordinate_contract,
        hash_config=hash_config,
    )


__all__ = [
    "PropagationScene",
    "SceneFaceDim",
    "TransceiverPlacement",
    "build_propagation_scene",
    "euler_rotation_matrix",
]
