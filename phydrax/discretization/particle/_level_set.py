#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Voxel LEVEL_SET rigid shapes and symmetric physical-area contact quadrature.

The field is the trilinear interpolant, not an exact signed distance. Each
surface direction contributes half its physical area; its conservative force
is the derivative of that discrete energy using the raw field gradient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...ein import contract
from ...geometry._certificate import DistanceSemantics
from ...geometry._voxel_sampling import PreparedVoxelGeometrySamples
from ...typing import parse
from ..spatial._sdf_subgrid import (
    PreparedQuantizedSubgridSDF,
    sample_quantized_subgrid_sdf,
)
from ._core import ParticleDiscretization
from ._pair_state import ParticlePairKeys, ParticlePairKeySpace
from ._pairwise import ParticlePairGeometry, ParticlePairRelation
from ._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from ._rigid_contact import RigidContactGeometry
from ._rigid_shape import (
    AbstractPreparedRigidContactShape,
    AbstractRigidContactShapePlan,
    CompliantContactShapeKind,
    RigidContactGeometryBatch,
)
from ._signed_field import posed_signed_field_coordinates, PosedSignedFieldQueryResult


@final
class LevelSetMassPropertyEvidence(StrictModule):
    active_voxels: Array
    boundary_cells: Array
    spacing: Array
    quadrature_volume: Array
    volume_error_bound: Array
    relative_volume_error_bound: Array
    center_of_mass: Array
    inertia_per_mass: Array
    center_of_mass_error_bound: Array
    inertia_per_mass_error_bound: Array
    finite: Array
    positive_definite: Array
    successful: Array
    exact_properties: bool = eqx.field(static=True)


class _HostQuadratureData(NamedTuple):
    centers: np.ndarray
    values: np.ndarray
    spacing: np.ndarray
    inside: np.ndarray
    boundary: np.ndarray
    count: int
    boundary_count: int
    volume: float
    volume_error: float
    center: np.ndarray
    inertia: np.ndarray
    lipschitz: float
    evaluation_error: Array
    dtype: jnp.dtype
    source_fingerprint: dict[str, object]


def _prepare_voxel_quadrature(
    samples: PreparedVoxelGeometrySamples,
    nodes: np.ndarray,
    /,
) -> _HostQuadratureData:
    if samples.certificate.distance_semantics != DistanceSemantics.LEVEL_SET:
        raise ValueError("Level-set templates require LEVEL_SET sampling semantics.")
    grid = samples.field.grid
    if (
        grid.dimension != 3
        or samples.field.values.ndim != 2
        or any(grid.address_plan.periodic_axes)
    ):
        raise ValueError(
            "Level-set templates require nonperiodic scalar 3-D voxel fields."
        )
    resolution = grid.address_plan.resolution
    active = np.asarray(grid.voxel_active)
    if np.count_nonzero(active) != resolution**3 or not bool(
        np.asarray(grid.evidence.successful)
    ):
        raise ValueError(
            "Mass quadrature requires the complete volume-domain voxel support."
        )
    centers = np.asarray(grid.voxel_centers())[active]
    values = np.asarray(samples.field.values)[active]
    if np.any(~np.isfinite(values)):
        raise ValueError("Volume-domain field samples must be finite.")
    lower = np.asarray(grid.address_plan.lower)
    upper = np.asarray(grid.address_plan.upper)
    spacing = (upper - lower) / resolution
    voxel_volume = float(np.prod(spacing))
    inside = values < 0.0
    count = int(np.count_nonzero(inside))
    if count == 0:
        raise ValueError("Level-set template has no resolved interior volume.")
    volume = count * voxel_volume
    center = np.mean(centers[inside], axis=0)
    offsets = centers[inside] - center
    inertia = (
        np.eye(3) * np.mean(np.sum(offsets**2, axis=1)) - offsets.T @ offsets / count
    )
    # Finite differences bound each component of the trilinear gradient.
    integer = np.rint((centers - lower) / spacing - 0.5).astype(np.int64)
    dense = np.empty((resolution,) * 3, dtype=np.float64)
    dense[integer[:, 0], integer[:, 1], integer[:, 2]] = values
    slopes = np.array(
        [np.max(np.abs(np.diff(dense, axis=a))) / spacing[a] for a in range(3)]
    )
    lipschitz = float(np.sqrt(np.sum(slopes**2)))
    field_error = samples.certificate.evaluation_error
    source_error = 0.0 if field_error is None else field_error
    uncertainty = lipschitz * 0.5 * float(np.sqrt(np.sum(spacing**2))) + source_error
    boundary = np.abs(values) <= uncertainty
    boundary_count = int(np.count_nonzero(boundary))
    volume_error = boundary_count * voxel_volume
    boundary_faces = np.concatenate(
        [np.take(dense, i, axis=a).ravel() for a in range(3) for i in (0, -1)]
    )
    if np.any(boundary_faces <= uncertainty):
        raise ValueError(
            "The resolved interior must be enclosed by a positive field margin."
        )
    query = samples.field.sample_multilinear_with_gradient(jnp.asarray(nodes))
    if not bool(np.all(np.asarray(query.supported))):
        raise ValueError("Surface nodes require complete interpolation stencils.")
    dtype = samples.field.values.dtype
    return _HostQuadratureData(
        centers=centers,
        values=values,
        spacing=spacing,
        inside=inside,
        boundary=boundary,
        count=count,
        boundary_count=boundary_count,
        volume=volume,
        volume_error=volume_error,
        center=center,
        inertia=inertia,
        lipschitz=lipschitz,
        evaluation_error=samples.evidence.maximum_enclosure_width.astype(dtype),
        dtype=dtype,
        source_fingerprint={
            "sampling": samples.sampling_id,
            "field": array_tree_fingerprint(samples.field.values),
        },
    )


def _prepare_subgrid_sdf_quadrature(
    samples: PreparedQuantizedSubgridSDF,
    nodes: np.ndarray,
    exact: bool,
    /,
) -> _HostQuadratureData:
    if not samples.evidence.finite:
        raise ValueError("Quantized subgrid SDF evidence must be finite.")
    lower = np.asarray(samples.lower_bound, dtype=np.float64)
    upper = np.asarray(samples.upper_bound, dtype=np.float64)
    fine_dims = samples.fine_dims
    quad_dims = tuple(min(dim, 64) for dim in fine_dims)
    spacing = (upper - lower) / np.asarray(quad_dims, dtype=np.float64)
    axes = [
        lower[a] + (np.arange(quad_dims[a], dtype=np.float64) + 0.5) * spacing[a]
        for a in range(3)
    ]
    # Retain the published coordinate bank once; broadcasting the axes avoids
    # three additional dense coordinate grids and a list of per-tile results.
    center_grid = np.empty((*quad_dims, 3), dtype=np.float64)
    for axis, coordinates in enumerate(axes):
        shape = [1, 1, 1]
        shape[axis] = coordinates.size
        center_grid[..., axis] = coordinates.reshape(shape)
    centers = center_grid.reshape(-1, 3)
    chunk = samples.plan.batch_size
    values = np.empty(centers.shape[0], dtype=np.float64)
    for start in range(0, centers.shape[0], chunk):
        stop = min(start + chunk, centers.shape[0])
        res = sample_quantized_subgrid_sdf(
            samples, jnp.asarray(centers[start:stop], dtype=jnp.float64)
        )
        values[start:stop] = np.asarray(res.distance, dtype=np.float64)
    if np.any(~np.isfinite(values)):
        raise ValueError("Quantized subgrid SDF samples must be finite.")
    voxel_volume = float(np.prod(spacing))
    inside = values < 0.0
    count = int(np.count_nonzero(inside))
    if count == 0:
        raise ValueError("Level-set template has no resolved interior volume.")
    volume = count * voxel_volume
    offsets = centers[inside]
    center = np.mean(offsets, axis=0)
    offsets -= center
    inertia = (
        np.eye(3) * np.mean(np.sum(offsets**2, axis=1)) - offsets.T @ offsets / count
    )
    dense = values.reshape(quad_dims)
    slopes = np.array(
        [np.max(np.abs(np.diff(dense, axis=a))) / spacing[a] for a in range(3)]
    )
    lipschitz = float(np.sqrt(np.sum(slopes**2)))
    if samples.evidence.source_lipschitz_bound is not None:
        lipschitz = max(lipschitz, float(samples.evidence.source_lipschitz_bound))
    source_error = (
        0.0
        if samples.evidence.source_evaluation_error is None
        else float(samples.evidence.source_evaluation_error)
    )
    total_error = (
        float(samples.quantization_error_bound)
        + float(samples.evidence.max_linearity_pruning_error)
        + source_error
    )
    uncertainty = lipschitz * 0.5 * float(np.sqrt(np.sum(spacing**2))) + total_error
    boundary = np.abs(values) <= uncertainty
    boundary_count = int(np.count_nonzero(boundary))
    volume_error = boundary_count * voxel_volume
    boundary_faces = np.concatenate(
        [np.take(dense, i, axis=a).ravel() for a in range(3) for i in (0, -1)]
    )
    margin_floor = 0.0 if exact else uncertainty
    if np.any(boundary_faces <= margin_floor):
        raise ValueError(
            "The resolved interior must be enclosed by a positive field margin."
        )
    node_query = sample_quantized_subgrid_sdf(
        samples, jnp.asarray(nodes, dtype=jnp.float64)
    )
    if not (
        bool(np.all(np.isfinite(np.asarray(node_query.distance))))
        and bool(np.all(np.isfinite(np.asarray(node_query.gradient))))
    ):
        raise ValueError("Surface nodes must evaluate to finite subgrid SDF values.")
    dtype = jnp.dtype(jnp.float64)
    return _HostQuadratureData(
        centers=centers,
        values=values,
        spacing=spacing,
        inside=inside,
        boundary=boundary,
        count=count,
        boundary_count=boundary_count,
        volume=volume,
        volume_error=volume_error,
        center=center,
        inertia=inertia,
        lipschitz=lipschitz,
        evaluation_error=jnp.asarray(total_error, dtype=dtype),
        dtype=dtype,
        source_fingerprint={"subgrid_sdf": samples.sdf_id},
    )


def _validate_template_surface_inputs(
    surface_node_ids: ArrayLike,
    surface_node_positions: ArrayLike,
    physical_surface_area_weights: ArrayLike,
    material_id: int,
    volume_tolerance: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray(surface_node_ids)
    nodes = np.asarray(surface_node_positions, dtype=np.float64)
    weights = np.asarray(physical_surface_area_weights, dtype=np.float64)
    if ids.ndim != 1 or ids.size == 0 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Surface node IDs must be a nonempty integer vector.")
    if np.any(ids < 0) or np.unique(ids).size != ids.size:
        raise ValueError("Surface node IDs must be unique and nonnegative.")
    if nodes.shape != (ids.size, 3) or weights.shape != ids.shape:
        raise ValueError("Surface nodes and physical area weights must match IDs.")
    if (
        np.any(~np.isfinite(nodes))
        or np.any(~np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("Surface nodes must be finite and area weights positive in m².")
    if material_id < 0 or not np.isfinite(volume_tolerance) or volume_tolerance < 0.0:
        raise ValueError("Material ID and volume tolerance must be nonnegative.")
    return ids, nodes, weights


def _resolve_template_mass_properties(
    quad: _HostQuadratureData,
    exact_volume: float | None,
    exact_center_of_mass: ArrayLike | None,
    exact_inertia_per_mass: ArrayLike | None,
    volume_tolerance: float,
    /,
) -> tuple[bool, float, np.ndarray, np.ndarray]:
    provided = (
        exact_volume is not None,
        exact_center_of_mass is not None,
        exact_inertia_per_mass is not None,
    )
    if any(provided) and not all(provided):
        raise ValueError(
            "Exact volume, COM, and inertia per mass must be supplied together."
        )
    exact = all(provided)
    if exact:
        if (
            exact_volume is None
            or exact_center_of_mass is None
            or exact_inertia_per_mass is None
        ):
            raise ValueError("Exact mass properties are incomplete.")
        center = np.asarray(exact_center_of_mass, dtype=np.float64)
        inertia = np.asarray(exact_inertia_per_mass, dtype=np.float64)
        supplied_volume = float(exact_volume)
    else:
        center = quad.center
        inertia = quad.inertia
        supplied_volume = quad.volume
        if quad.volume_error / quad.volume > volume_tolerance:
            raise ValueError(
                "Voxel volume error bound exceeds volume_tolerance; refine or supply exact properties."
            )
    if (
        center.shape != (3,)
        or inertia.shape != (3, 3)
        or not np.allclose(inertia, inertia.T, rtol=0.0, atol=1e-14)
    ):
        raise ValueError(
            "COM and symmetric inertia per mass have invalid shapes or symmetry."
        )
    if (
        not np.isfinite(supplied_volume)
        or supplied_volume <= 0.0
        or np.any(~np.isfinite(center))
        or np.any(~np.isfinite(inertia))
        or np.min(np.linalg.eigvalsh(inertia)) <= 0.0
    ):
        raise ValueError(
            "Mass properties require positive volume and finite SPD inertia."
        )
    return exact, supplied_volume, center, inertia


def _build_template_mass_evidence(
    quad: _HostQuadratureData,
    center: np.ndarray,
    nodes: np.ndarray,
    quadrature_center: np.ndarray,
    quadrature_inertia: np.ndarray,
    exact: bool,
    dtype: jnp.dtype,
    /,
) -> tuple[float, LevelSetMassPropertyEvidence]:
    # Entire represented negative region plus the uncertain boundary shell is enclosed.
    represented = quad.inside | quad.boundary
    radius = max(
        float(np.max(np.sqrt(np.sum((quad.centers[represented] - center) ** 2, axis=1))))
        + float(np.sqrt(np.sum(quad.spacing**2))),
        float(np.max(np.sqrt(np.sum((nodes - center) ** 2, axis=1)))),
    )
    lower_volume = quad.volume - quad.volume_error
    com_error = (
        quad.volume_error * radius / lower_volume if lower_volume > 0.0 else np.inf
    )
    inertia_error = (
        4.0 * radius**2 * quad.volume_error / lower_volume
        + 2.0 * radius * com_error
        + com_error**2
        + float(np.sum(quad.spacing**2)) / 6.0
        if lower_volume > 0.0
        else np.inf
    )
    evidence = LevelSetMassPropertyEvidence(
        jnp.asarray(quad.count, dtype=jnp.int32),
        jnp.asarray(quad.boundary_count, dtype=jnp.int32),
        jnp.asarray(quad.spacing, dtype=dtype),
        jnp.asarray(quad.volume, dtype=dtype),
        jnp.asarray(quad.volume_error, dtype=dtype),
        jnp.asarray(quad.volume_error / quad.volume, dtype=dtype),
        jnp.asarray(quadrature_center, dtype=dtype),
        jnp.asarray(quadrature_inertia, dtype=dtype),
        jnp.asarray(com_error, dtype=dtype),
        jnp.asarray(inertia_error, dtype=dtype),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
        exact,
    )
    return radius, evidence


@final
class LevelSetShapeTemplatePlan(StrictModule):
    """Immutable field, quadrature and mass-property preparation.

    Accepts either dense volume-domain :class:`PreparedVoxelGeometrySamples` or
    sparse two-level :class:`PreparedQuantizedSubgridSDF` fields. None of this
    host preparation runs inside a compiled contact evaluation.
    """

    samples: PreparedVoxelGeometrySamples | PreparedQuantizedSubgridSDF
    surface_node_ids: Array
    surface_node_positions: Array
    physical_surface_area_weights: Array
    center_of_mass: Array
    inertia_per_mass: Array
    volume: Array
    bounding_radius: Array
    lipschitz_bound: Array
    evaluation_error: Array
    evidence: LevelSetMassPropertyEvidence
    material_id: int = eqx.field(static=True)
    template_id: str = eqx.field(static=True)

    def __init__(
        self,
        samples: PreparedVoxelGeometrySamples | PreparedQuantizedSubgridSDF,
        surface_node_ids: ArrayLike,
        surface_node_positions: ArrayLike,
        physical_surface_area_weights: ArrayLike,
        material_id: int,
        /,
        *,
        volume_tolerance: float = 1.0e-8,
        exact_volume: float | None = None,
        exact_center_of_mass: ArrayLike | None = None,
        exact_inertia_per_mass: ArrayLike | None = None,
        template_id: str | None = None,
    ) -> None:
        ids, nodes, weights = _validate_template_surface_inputs(
            surface_node_ids,
            surface_node_positions,
            physical_surface_area_weights,
            material_id,
            volume_tolerance,
        )
        exact_requested = (
            exact_volume is not None
            and exact_center_of_mass is not None
            and exact_inertia_per_mass is not None
        )
        if (
            any(
                v is not None
                for v in (exact_volume, exact_center_of_mass, exact_inertia_per_mass)
            )
            and not exact_requested
        ):
            raise ValueError(
                "Exact volume, COM, and inertia per mass must be supplied together."
            )
        if isinstance(samples, PreparedVoxelGeometrySamples):
            quad = _prepare_voxel_quadrature(samples, nodes)
        elif isinstance(samples, PreparedQuantizedSubgridSDF):
            quad = _prepare_subgrid_sdf_quadrature(samples, nodes, exact_requested)
        else:
            raise TypeError(
                "samples must be PreparedVoxelGeometrySamples or PreparedQuantizedSubgridSDF."
            )
        quadrature_center = quad.center.copy()
        quadrature_inertia = quad.inertia.copy()
        exact, supplied_volume, center, inertia = _resolve_template_mass_properties(
            quad,
            exact_volume,
            exact_center_of_mass,
            exact_inertia_per_mass,
            volume_tolerance,
        )
        dtype = quad.dtype
        radius, evidence = _build_template_mass_evidence(
            quad, center, nodes, quadrature_center, quadrature_inertia, exact, dtype
        )
        self.samples = samples
        self.surface_node_ids = jnp.asarray(ids, dtype=jnp.int64)
        self.surface_node_positions = jnp.asarray(nodes, dtype=dtype)
        self.physical_surface_area_weights = jnp.asarray(weights, dtype=dtype)
        self.center_of_mass = jnp.asarray(center, dtype=dtype)
        self.inertia_per_mass = jnp.asarray(inertia, dtype=dtype)
        self.volume = jnp.asarray(supplied_volume, dtype=dtype)
        self.bounding_radius = jnp.asarray(radius, dtype=dtype)
        self.lipschitz_bound = jnp.asarray(quad.lipschitz, dtype=dtype)
        self.evaluation_error = quad.evaluation_error
        self.evidence = evidence
        self.material_id = material_id
        fp_payload: dict[str, object] = {
            "kind": "level-set-template",
            **quad.source_fingerprint,
            "properties": array_tree_fingerprint(
                {
                    "ids": ids,
                    "nodes": nodes,
                    "areas": weights,
                    "volume": supplied_volume,
                    "center": center,
                    "inertia": inertia,
                }
            ),
            "material": material_id,
            "tolerance": volume_tolerance,
            "exact": exact,
        }
        generated = canonical_fingerprint(fp_payload)
        self.template_id = generated if template_id is None else template_id
        if not self.template_id:
            raise ValueError("template_id must be nonempty.")


@final
class LevelSetRigidShapeSetPlan(AbstractRigidContactShapePlan):
    templates: tuple[LevelSetShapeTemplatePlan, ...]
    owner_template_ids: Array
    owner_material_ids: Array
    fixed_mask: Array
    maximum_contact_routes: int = eqx.field(static=True)
    maximum_candidate_slots: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)

    def __init__(
        self,
        templates: tuple[LevelSetShapeTemplatePlan, ...],
        owner_template_ids: ArrayLike,
        owner_material_ids: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        maximum_contact_routes: int,
        maximum_candidate_slots: int,
        plan_id: str | None = None,
    ) -> None:
        if not templates or maximum_contact_routes < 0 or maximum_candidate_slots < 0:
            raise ValueError("Templates are required and capacities must be nonnegative.")
        ids = np.asarray(owner_template_ids)
        materials = np.asarray(owner_material_ids)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or materials.shape != ids.shape
            or not np.issubdtype(materials.dtype, np.integer)
        ):
            raise ValueError(
                "Owner template and material IDs must be aligned integer vectors."
            )
        if np.any(ids < 0) or np.any(ids >= len(templates)) or np.any(materials < 0):
            raise ValueError("Owner IDs are out of range.")
        first_samples = templates[0].samples
        if isinstance(first_samples, PreparedVoxelGeometrySamples):
            schema = first_samples.field.grid.grid_id
            if any(
                not isinstance(t.samples, PreparedVoxelGeometrySamples)
                or t.samples.field.grid.grid_id != schema
                or t.surface_node_ids.shape != templates[0].surface_node_ids.shape
                or t.samples.field.values.dtype != first_samples.field.values.dtype
                for t in templates
            ):
                raise ValueError(
                    "Templates require shared voxel topology, dtype and node capacity."
                )
        elif isinstance(first_samples, PreparedQuantizedSubgridSDF):
            if any(
                not isinstance(t.samples, PreparedQuantizedSubgridSDF)
                or t.surface_node_ids.shape != templates[0].surface_node_ids.shape
                or t.surface_node_positions.dtype
                != templates[0].surface_node_positions.dtype
                for t in templates
            ):
                raise ValueError(
                    "Subgrid-SDF level-set templates require shared field kind, dtype and node capacity."
                )
        else:
            raise TypeError(
                "Templates must use PreparedVoxelGeometrySamples or PreparedQuantizedSubgridSDF."
            )
        if len(set(t.template_id for t in templates)) != len(templates):
            raise ValueError("Identical templates must share one template slot.")
        fixed = (
            np.zeros(ids.shape, dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != ids.shape:
            raise ValueError("fixed_mask must match owner capacity.")
        self.templates = templates
        self.owner_template_ids = jnp.asarray(ids, dtype=jnp.int32)
        self.owner_material_ids = jnp.asarray(materials, dtype=jnp.int32)
        self.fixed_mask = jnp.asarray(fixed)
        self.maximum_contact_routes = maximum_contact_routes
        self.maximum_candidate_slots = maximum_candidate_slots
        self.shape_kind = parse("level_set", CompliantContactShapeKind, "shape_kind")
        generated = canonical_fingerprint(
            {
                "kind": "level-set-shape-set",
                "templates": [t.template_id for t in templates],
                "owners": array_tree_fingerprint(
                    {"templates": ids, "materials": materials, "fixed": fixed}
                ),
                "routes": maximum_contact_routes,
                "scratch": maximum_candidate_slots,
            }
        )
        self.plan_id = generated if plan_id is None else plan_id
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def rigid_body_plan(self, particles: ParticleDiscretization, /) -> RigidBodySetPlan:
        if particles.ambient_dimension != 3 or self.owner_template_ids.shape != (
            particles.capacity,
        ):
            raise ValueError("Level-set bodies require matching 3-D particle capacity.")
        inertia = (
            jnp.stack([t.inertia_per_mass for t in self.templates])[
                self.owner_template_ids
            ]
            * particles.safe_masses[:, None, None]
        )
        return RigidBodySetPlan(
            self.owner_material_ids,
            inertia,
            fixed_mask=self.fixed_mask,
            name="level-set-bodies",
        )

    def prepare(
        self, particles: ParticleDiscretization, /
    ) -> PreparedLevelSetRigidShapeSet:
        return PreparedLevelSetRigidShapeSet(self, particles)


@final
class PreparedLevelSetRigidShapeSet(AbstractPreparedRigidContactShape):
    plan: LevelSetRigidShapeSetPlan
    bodies: PreparedRigidBodySet
    bounding_radii: Array
    material_ids: Array
    contact_material_ids: Array
    volumes: Array
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)
    shape_id: str = eqx.field(static=True)
    routes_per_pair: int = eqx.field(static=True)

    def __init__(
        self, plan: LevelSetRigidShapeSetPlan, particles: ParticleDiscretization, /
    ) -> None:
        self.plan = plan
        self.bodies = plan.rigid_body_plan(particles).prepare(particles)
        self.bounding_radii = jnp.stack([t.bounding_radius for t in plan.templates])[
            plan.owner_template_ids
        ]
        self.material_ids = plan.owner_material_ids
        self.contact_material_ids = self.material_ids
        self.volumes = jnp.stack([t.volume for t in plan.templates])[
            plan.owner_template_ids
        ]
        self.shape_kind = plan.shape_kind
        self.routes_per_pair = 2 * plan.templates[0].surface_node_ids.size
        self.shape_id = canonical_fingerprint(
            {
                "kind": "prepared-level-set-shapes",
                "plan": plan.plan_id,
                "bodies": self.bodies.prepared_id,
                "measure": "symmetric-half-physical-area",
            }
        )

    def contact_capacity(self, pair_capacity: int, maximum_contact_routes: int, /) -> int:
        if pair_capacity * self.routes_per_pair > self.plan.maximum_candidate_slots:
            raise ValueError(
                "Level-set candidate scratch exceeds maximum_candidate_slots."
            )
        return min(
            super().contact_capacity(pair_capacity, maximum_contact_routes),
            self.plan.maximum_contact_routes,
        )

    def evaluate_signed_field_query(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        world_points: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> PosedSignedFieldQueryResult:
        query = evaluate_level_set_point_query(
            self, kinematics, body_indices, world_points, shape_scale=shape_scale
        )
        ids = self.plan.owner_template_ids[body_indices]
        bounds = jnp.stack([t.lipschitz_bound for t in self.plan.templates])[ids]
        errors = jnp.stack([t.evaluation_error for t in self.plan.templates])[ids]
        scale = (
            jnp.ones((self.bodies.capacity,), dtype=world_points.dtype)
            if shape_scale is None
            else shape_scale
        )
        supported = (
            query.stencil_complete
            & jnp.isfinite(errors)
            & jnp.isfinite(query.field_value)
        )
        return PosedSignedFieldQueryResult(
            jnp.where(supported, query.field_value, jnp.nan),
            jnp.where(supported, bounds, jnp.inf),
            jnp.where(supported, errors * scale[body_indices], jnp.inf),
            supported,
            jnp.all(supported),
            self.shape_id,
        )

    def safe_query_points(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> Array:
        templates = self.plan.owner_template_ids[body_indices]
        local = jnp.stack(
            [t.surface_node_positions[0] - t.center_of_mass for t in self.plan.templates]
        )[templates]
        scale = (
            jnp.ones((self.bodies.capacity,), dtype=kinematics.position.dtype)
            if shape_scale is None
            else shape_scale
        )
        rotation = quaternion_rotation_matrix(kinematics.orientation)[body_indices]
        return kinematics.position[body_indices] + contract(
            "bij,bj->bi", rotation, local * scale[body_indices, None]
        )

    def pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        /,
        *,
        maximum_contact_routes: int,
        center_geometry: ParticlePairGeometry | None = None,
        distance_tolerance: float = 1.0e-12,
    ) -> RigidContactGeometryBatch:
        del center_geometry, distance_tolerance
        scratch = pairs.valid.size * self.routes_per_pair
        if scratch > self.plan.maximum_candidate_slots:
            raise ValueError(
                "Level-set pair quadrature exceeds candidate scratch capacity."
            )
        node_count = self.routes_per_pair // 2
        source = jnp.repeat(
            jnp.stack((pairs.left_indices, pairs.right_indices), axis=1).reshape(-1),
            node_count,
        )
        target = jnp.repeat(
            jnp.stack((pairs.right_indices, pairs.left_indices), axis=1).reshape(-1),
            node_count,
        )
        node = jnp.tile(jnp.arange(node_count, dtype=jnp.int32), pairs.valid.size * 2)
        pair_valid = jnp.repeat(pairs.valid, self.routes_per_pair)
        template = self.plan.owner_template_ids[source]
        nodes = jnp.stack(
            [
                t.surface_node_positions - t.center_of_mass[None, :]
                for t in self.plan.templates
            ]
        )[template, node]
        rotation = quaternion_rotation_matrix(kinematics.orientation)
        world = kinematics.position[source] + contract(
            "bij,bj->bi", rotation[source], nodes * shape_scale[source, None]
        )
        bounds = self.bounding_radii * shape_scale
        candidate = pair_valid & (
            jnp.sum((world - kinematics.position[target]) ** 2, axis=1)
            <= bounds[target] ** 2
        )
        first_samples = self.plan.templates[0].samples
        if isinstance(first_samples, PreparedVoxelGeometrySamples):
            # Complete positive boundary cells certify exterior nodes as noncontacts;
            # no field sample or gradient is extrapolated outside the voxel box.
            target_template = self.plan.owner_template_ids[target]
            target_com = jnp.stack([t.center_of_mass for t in self.plan.templates])[
                target_template
            ]
            local_query = (
                contract(
                    "bji,bj->bi", rotation[target], world - kinematics.position[target]
                )
                / shape_scale[target, None]
                + target_com
            )
            grid = first_samples.field.grid
            lower = jnp.asarray(grid.address_plan.lower, dtype=world.dtype)
            upper = jnp.asarray(grid.address_plan.upper, dtype=world.dtype)
            half_spacing = 0.5 * (upper - lower) / grid.address_plan.resolution
            candidate = candidate & jnp.all(
                (local_query >= (lower + half_spacing)[None, :])
                & (local_query < (upper - half_spacing)[None, :]),
                axis=1,
            )
        safe_world = jnp.where(
            candidate[:, None],
            world,
            self.safe_query_points(kinematics, target, shape_scale=shape_scale),
        )
        query = evaluate_level_set_point_query(
            self, kinematics, target, safe_world, shape_scale=shape_scale
        )
        valid = candidate & query.valid
        contact_point = world
        source_arm = contact_point - kinematics.position[source]
        target_arm = contact_point - kinematics.position[target]
        relative = (
            kinematics.velocity[source]
            + jnp.cross(kinematics.angular_velocity[source], source_arm)
            - kinematics.velocity[target]
            - jnp.cross(kinematics.angular_velocity[target], target_arm)
        )
        normal_velocity = jnp.sum(relative * query.unit_normal, axis=1)
        area = (
            0.5
            * jnp.stack([t.physical_surface_area_weights for t in self.plan.templates])[
                template, node
            ]
            * shape_scale[source] ** 2
        )
        base = pair_key_space.keys(pairs)
        body_keys = jnp.repeat(base.keys, self.routes_per_pair, axis=0)
        side = (
            self.bodies.particles.particle_ids[source]
            > self.bodies.particles.particle_ids[target]
        ).astype(jnp.int64)
        node_ids = jnp.stack([t.surface_node_ids for t in self.plan.templates])[
            template, node
        ]
        keys = jnp.stack(
            (jnp.full_like(side, 4), body_keys[:, 1], body_keys[:, 2], side, node_ids),
            axis=1,
        )
        # Histories live on penetrating nodes, remapped by stable identity each evaluation.
        key_valid = valid & (query.gap < 0.0)
        count = jnp.sum(key_valid, dtype=jnp.int32)
        active = jnp.sum(valid & (query.gap < 0.0), dtype=jnp.int32)
        capacity = min(scratch, maximum_contact_routes, self.plan.maximum_contact_routes)
        overflow = count > capacity
        successful = base.successful & ~jnp.any(candidate & ~query.valid) & ~overflow
        geometry = RigidContactGeometry(
            query.unit_normal,
            query.gap,
            jnp.maximum(-query.gap, 0.0),
            jnp.zeros_like(query.gap),
            contact_point,
            source_arm,
            target_arm,
            source_arm,
            target_arm,
            relative,
            normal_velocity,
            relative - normal_velocity[:, None] * query.unit_normal,
            kinematics.angular_velocity[source],
            kinematics.angular_velocity[target],
            keys,
            node_ids,
            jnp.zeros_like(node),
            key_valid,
            (candidate & ~query.valid).astype(jnp.int32),
            query.gradient_margin,
            successful,
            "rigid-contact:level-set",
            source,
            target,
            query.raw_gradient,
            area,
            jnp.zeros_like(valid),
            query.gradient_margin,
            jnp.zeros_like(query.gap),
        )
        if capacity < scratch:
            order = jax.lax.stop_gradient(jnp.argsort(~key_valid, stable=True)[:capacity])

            def gather(value: Array) -> Array:
                return value[order] if value.ndim > 0 else value

            geometry = jax.tree.map(gather, geometry)
            keys = keys[order]
            key_valid = key_valid[order]
            source = source[order]
            target = target[order]
        keys = jnp.where(key_valid[:, None], keys, -1)
        return RigidContactGeometryBatch(
            geometry,
            ParticlePairKeys(keys, key_valid, successful, pair_key_space.key_space_id),
            count,
            active,
            capacity,
            overflow,
            successful,
            self.shape_id,
            self.material_ids[source],
            self.material_ids[target],
        )


@final
class LevelSetPointQueryResult(StrictModule):
    field_value: Array
    gap: Array
    raw_gradient: Array
    unit_normal: Array
    contact_point: Array
    mean_curvature: Array
    effective_radius: Array
    stencil_complete: Array
    gradient_margin: Array
    curvature_valid: Array
    valid: Array
    successful: Array
    field_id: str = eqx.field(static=True)


def evaluate_level_set_point_query(
    shape: PreparedLevelSetRigidShapeSet,
    kinematics: RigidBodyKinematics,
    body_indices: Array,
    world_points: Array,
    /,
    *,
    shape_scale: Array | None = None,
) -> LevelSetPointQueryResult:
    """Shared DEM/MPM posed query; no extrapolation or fabricated normal."""
    local, indices, route_scale, pose_supported = posed_signed_field_coordinates(
        kinematics,
        body_indices,
        world_points,
        shape.bodies.particles.active_mask,
        shape_scale=shape_scale,
        rotate=False,
    )
    rotation = quaternion_rotation_matrix(kinematics.orientation)[indices]
    local = contract("bji,bj->bi", rotation, local)
    template_ids = shape.plan.owner_template_ids[indices]
    values = jnp.zeros((world_points.shape[0],), dtype=world_points.dtype)
    gradient = jnp.zeros_like(world_points)
    complete = jnp.zeros(values.shape, dtype=jnp.bool_)
    for index, template in enumerate(shape.plan.templates):
        query_local = local + template.center_of_mass[None, :]
        selected = template_ids == index
        if isinstance(template.samples, PreparedQuantizedSubgridSDF):
            sdf_result = sample_quantized_subgrid_sdf(template.samples, query_local)
            sdf_complete = (
                sdf_result.in_bounds
                & (~sdf_result.degenerate_gradient)
                & jnp.isfinite(sdf_result.distance)
                & jnp.all(jnp.isfinite(sdf_result.gradient), axis=-1)
            )
            values = jnp.where(selected, sdf_result.distance.astype(values.dtype), values)
            gradient = jnp.where(
                selected[:, None], sdf_result.gradient.astype(gradient.dtype), gradient
            )
            complete = jnp.where(selected, sdf_complete, complete)
        else:
            voxel_result = template.samples.field.sample_multilinear_with_gradient(
                query_local
            )
            values = jnp.where(selected, voxel_result.values, values)
            gradient = jnp.where(selected[:, None], voxel_result.gradient, gradient)
            complete = jnp.where(selected, voxel_result.stencil_complete, complete)
    raw = contract("bij,bj->bi", rotation, gradient)
    squared = jnp.sum(raw**2, axis=1)
    norm = jnp.sqrt(jnp.where(squared > 0.0, squared, 1.0))
    bound = jnp.stack([t.lipschitz_bound for t in shape.plan.templates])[template_ids]
    margin = (
        jnp.where(squared > 0.0, norm, 0.0) - jnp.sqrt(jnp.finfo(raw.dtype).eps) * bound
    )
    complete = complete & pose_supported
    valid = (
        complete
        & (margin > 0.0)
        & jnp.isfinite(values)
        & jnp.all(jnp.isfinite(raw), axis=1)
        & (route_scale > 0.0)
    )
    normal = jnp.where(valid[:, None], raw / norm[:, None], 0.0)
    value = values * route_scale
    return LevelSetPointQueryResult(
        value,
        value,
        raw,
        normal,
        world_points,
        jnp.zeros_like(value),
        jnp.zeros_like(value),
        complete,
        margin,
        jnp.zeros_like(valid),
        valid,
        jnp.all(valid),
        shape.shape_id,
    )


@final
class VLSDEMContactResult(StrictModule):
    """Volumetric Level-Set DEM (VLS-DEM) overlap energy, centroid, and conservative loads."""

    overlap_volume: Array
    overlap_energy: Array
    contact_point: Array
    normal: Array
    force_left: Array
    torque_left: Array
    aabe_lower: Array
    aabe_upper: Array
    aabe_nonempty: Array
    overlapping: Array


def _smeared_heaviside(signed: Array, width: Array, /) -> Array:
    """C^2 cosine smeared Heaviside H_eps(s) transitioning smoothly on [-eps, +eps]."""
    ratio = jnp.clip(signed / width, -1.0, 1.0)
    smooth = 0.5 * (1.0 + ratio + jnp.sin(jnp.pi * ratio) / jnp.pi)
    return jnp.where(
        signed <= -width,
        jnp.asarray(0.0, dtype=signed.dtype),
        jnp.where(signed >= width, jnp.asarray(1.0, dtype=signed.dtype), smooth),
    )


def _smeared_dirac(signed: Array, width: Array, /) -> Array:
    """Exact derivative delta_eps(s) = dH_eps/ds supported on [-eps, +eps]."""
    inside = jnp.abs(signed) < width
    ratio = jnp.clip(signed / width, -1.0, 1.0)
    return jnp.where(inside, 0.5 * (1.0 + jnp.cos(jnp.pi * ratio)) / width, 0.0)


def _aabe_intersection(
    left_position: Array,
    left_rotation: Array,
    left_half_extents: Array,
    right_position: Array,
    right_rotation: Array,
    right_half_extents: Array,
    padding: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Axis-aligned bounding-box intersection (AABE) tightening for two posed bodies."""
    left_aabb_h = contract("ij,j->i", jnp.abs(left_rotation), left_half_extents) + padding
    right_aabb_h = (
        contract("ij,j->i", jnp.abs(right_rotation), right_half_extents) + padding
    )
    lower = jnp.maximum(left_position - left_aabb_h, right_position - right_aabb_h)
    upper = jnp.minimum(left_position + left_aabb_h, right_position + right_aabb_h)
    nonempty = jnp.all(upper > lower)
    return lower, upper, nonempty


def _safe_norm(vec: Array, /, *, axis: int = -1, keepdims: bool = False) -> Array:
    """Reverse-mode AD-safe Euclidean norm with finite zero-vector gradients."""
    sq = jnp.sum(vec * vec, axis=axis, keepdims=keepdims)
    pos = sq > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _skew_matrix(v: Array, /) -> Array:
    z = jnp.asarray(0.0, dtype=v.dtype)
    return jnp.stack(
        (
            jnp.stack((z, -v[2], v[1])),
            jnp.stack((v[2], z, -v[0])),
            jnp.stack((-v[1], v[0], z)),
        )
    )


def _validate_vls_dem_inputs(
    sdf_left: Callable[[Array], Array],
    sdf_right: Callable[[Array], Array],
    left_position: ArrayLike,
    left_orientation: ArrayLike,
    right_position: ArrayLike,
    right_orientation: ArrayLike,
    left_half_extents: ArrayLike,
    right_half_extents: ArrayLike,
    stiffness: float,
    smearing_width: float | None,
    quadrature_resolution: int,
    energy_exponent: float,
    /,
) -> tuple[float, float | None, float, Array, Array, Array, Array, Array, Array]:
    if not callable(sdf_left) or not callable(sdf_right):
        raise TypeError("sdf_left and sdf_right must be callable.")
    stiff = float(stiffness)
    width_opt = None if smearing_width is None else float(smearing_width)
    exponent = float(energy_exponent)
    if (
        not np.isfinite(stiff)
        or stiff <= 0.0
        or (width_opt is not None and (not np.isfinite(width_opt) or width_opt <= 0.0))
        or not np.isfinite(exponent)
        or exponent < 1.0
    ):
        raise ValueError(
            "stiffness>0, smearing_width>0, and energy_exponent>=1 must be finite."
        )
    if (
        isinstance(quadrature_resolution, bool)
        or not isinstance(quadrature_resolution, int)
        or quadrature_resolution < 2
    ):
        raise ValueError("quadrature_resolution must be an integer >= 2.")
    pos_a = jnp.asarray(left_position, dtype=jnp.float64)
    ori_a = jnp.asarray(left_orientation, dtype=pos_a.dtype)
    pos_b = jnp.asarray(right_position, dtype=pos_a.dtype)
    ori_b = jnp.asarray(right_orientation, dtype=pos_a.dtype)
    ext_a = jnp.asarray(left_half_extents, dtype=pos_a.dtype)
    ext_b = jnp.asarray(right_half_extents, dtype=pos_a.dtype)
    if (
        pos_a.shape != (3,)
        or pos_b.shape != (3,)
        or ori_a.shape != (4,)
        or ori_b.shape != (4,)
        or ext_a.shape != (3,)
        or ext_b.shape != (3,)
    ):
        raise ValueError("VLS-DEM pose and half-extent shapes must be 3-D.")
    return stiff, width_opt, exponent, pos_a, ori_a, pos_b, ori_b, ext_a, ext_b


def _gauss_legendre_unit_box(
    quadrature_resolution: int, dtype: jnp.dtype, /
) -> tuple[Array, Array]:
    xi_1d, w_1d = np.polynomial.legendre.leggauss(quadrature_resolution)
    u_1d = jnp.asarray(0.5 * (xi_1d + 1.0), dtype=dtype)
    wu_1d = jnp.asarray(0.5 * w_1d, dtype=dtype)
    gx, gy, gz = jnp.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
    wx, wy, wz = jnp.meshgrid(wu_1d, wu_1d, wu_1d, indexing="ij")
    unit_nodes = jnp.stack((gx, gy, gz), axis=-1).reshape((-1, 3))
    unit_weights = (wx * wy * wz).reshape((-1,))
    return unit_nodes, unit_weights


def _vls_dem_contact_normal(
    grad_vol_a: Array,
    grad_vol_b: Array,
    pos_a: Array,
    pos_b: Array,
    overlapping: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    raw_normal = grad_vol_b - grad_vol_a
    raw_norm = _safe_norm(raw_normal)
    fallback_dir = pos_a - pos_b
    fallback_norm = _safe_norm(fallback_dir)
    fallback_unit = jnp.where(
        fallback_norm > 1.0e-30,
        fallback_dir / jnp.where(fallback_norm > 1.0e-30, fallback_norm, 1.0),
        jnp.asarray([1.0, 0.0, 0.0], dtype=dtype),
    )
    return jnp.where(
        overlapping & (raw_norm > 1.0e-14),
        raw_normal / jnp.where(raw_norm > 1.0e-14, raw_norm, 1.0),
        fallback_unit,
    )


def evaluate_vls_dem_contact(
    sdf_left: Callable[[Array], Array],
    sdf_right: Callable[[Array], Array],
    left_position: ArrayLike,
    left_orientation: ArrayLike,
    right_position: ArrayLike,
    right_orientation: ArrayLike,
    left_half_extents: ArrayLike,
    right_half_extents: ArrayLike,
    /,
    *,
    stiffness: float = 1.0,
    smearing_width: float | None = None,
    quadrature_resolution: int = 16,
    energy_exponent: float = 1.0,
) -> VLSDEMContactResult:
    """Evaluate volumetric level-set (VLS-DEM) contact for arbitrary non-convex grains.

    Computes tightened AABE intersection bounds and integrates smeared Heaviside
    ``H_eps(-phi_A) * H_eps(-phi_B)`` over 3-D Gauss-Legendre quadrature nodes inside
    the overlap box to yield volumetric overlap energy, centroid, energy-conserving
    normal, and conservative force/torque derived directly via ``jax.grad`` of the
    fixed-AABE discrete quadrature energy. When ``smearing_width`` is ``None``,
    automatically scales the smearing width to the body size and quadrature spacing.
    """
    stiff, width_opt, exponent, pos_a, ori_a, pos_b, ori_b, ext_a, ext_b = (
        _validate_vls_dem_inputs(
            sdf_left,
            sdf_right,
            left_position,
            left_orientation,
            right_position,
            right_orientation,
            left_half_extents,
            right_half_extents,
            stiffness,
            smearing_width,
            quadrature_resolution,
            energy_exponent,
        )
    )
    dtype = pos_a.dtype
    if width_opt is None:
        char_diameter = 2.0 * jnp.minimum(jnp.max(ext_a), jnp.max(ext_b))
        width = jnp.maximum(
            0.75 * char_diameter / jnp.asarray(quadrature_resolution, dtype=dtype),
            1.0e-12,
        )
    else:
        width = jnp.asarray(width_opt, dtype=dtype)
    rot_a = quaternion_rotation_matrix(ori_a)
    rot_b = quaternion_rotation_matrix(ori_b)

    lower, upper, nonempty = _aabe_intersection(
        pos_a, rot_a, ext_a, pos_b, rot_b, ext_b, width
    )
    span = jnp.where(nonempty, upper - lower, 0.0)
    box_volume = span[0] * span[1] * span[2]
    unit_nodes, unit_weights = _gauss_legendre_unit_box(quadrature_resolution, dtype)
    world_nodes = lower[None, :] + unit_nodes * span[None, :]
    dV = box_volume * unit_weights

    def phi_a_world(x: Array) -> Array:
        return jnp.asarray(sdf_left(contract("ji,j->i", rot_a, x - pos_a)), dtype=dtype)

    def phi_b_world(x: Array) -> Array:
        return jnp.asarray(sdf_right(contract("ji,j->i", rot_b, x - pos_b)), dtype=dtype)

    val_a, grad_a = jax.vmap(jax.value_and_grad(phi_a_world))(world_nodes)
    val_b, grad_b = jax.vmap(jax.value_and_grad(phi_b_world))(world_nodes)

    h_a = _smeared_heaviside(-val_a, width)
    h_b = _smeared_heaviside(-val_b, width)
    d_a = _smeared_dirac(-val_a, width)
    d_b = _smeared_dirac(-val_b, width)

    weighted = dV * h_a * h_b
    overlap_volume = jnp.where(nonempty, jnp.sum(weighted), 0.0)
    overlapping = nonempty & (overlap_volume > 0.0)

    safe_vol = jnp.where(overlapping, overlap_volume, 1.0)
    centroid = jnp.where(
        overlapping,
        contract("q,qi->i", weighted, world_nodes) / safe_vol,
        0.5 * (lower + upper),
    )

    def energy_from_volume(vol: Array) -> Array:
        active_vol = jnp.where(nonempty & (vol > 0.0), vol, 0.0)
        if exponent == 1.0:
            return jnp.asarray(stiff, dtype=dtype) * active_vol
        return jnp.asarray(stiff / exponent, dtype=dtype) * (active_vol**exponent)

    overlap_energy = energy_from_volume(overlap_volume)

    # Conservative force and torque directly via jax.grad of fixed-AABE quadrature energy.
    nodes_fixed = jax.lax.stop_gradient(world_nodes)
    dV_fixed = jax.lax.stop_gradient(dV)
    h_b_fixed = jax.lax.stop_gradient(h_b)

    def fixed_aabe_energy(c_a: Array, theta_a: Array) -> Array:
        rot_pert = (jnp.eye(3, dtype=dtype) + _skew_matrix(theta_a)) @ rot_a

        def eval_a(x: Array) -> Array:
            return jnp.asarray(
                sdf_left(contract("ji,j->i", rot_pert, x - c_a)), dtype=dtype
            )

        va_p = jax.vmap(eval_a)(nodes_fixed)
        vol_p = jnp.where(
            nonempty,
            jnp.sum(dV_fixed * _smeared_heaviside(-va_p, width) * h_b_fixed),
            0.0,
        )
        return energy_from_volume(vol_p)

    grad_pos_a, grad_theta_a = jax.grad(fixed_aabe_energy, argnums=(0, 1))(
        pos_a, jnp.zeros((3,), dtype=dtype)
    )
    force_left = jnp.where(overlapping, -grad_pos_a, 0.0)
    torque_left = jnp.where(overlapping, -grad_theta_a, 0.0)

    grad_vol_a = jnp.where(nonempty, contract("q,qi->i", dV * d_a * h_b, grad_a), 0.0)
    grad_vol_b = jnp.where(nonempty, contract("q,qi->i", dV * h_a * d_b, grad_b), 0.0)
    normal = _vls_dem_contact_normal(
        grad_vol_a, grad_vol_b, pos_a, pos_b, overlapping, dtype
    )
    return VLSDEMContactResult(
        overlap_volume,
        overlap_energy,
        centroid,
        normal,
        force_left,
        torque_left,
        lower,
        upper,
        nonempty,
        overlapping,
    )


def evaluate_vls_dem_voxel_contact(
    shapes: PreparedLevelSetRigidShapeSet,
    kinematics: RigidBodyKinematics,
    left_index: ArrayLike,
    right_index: ArrayLike,
    /,
    *,
    stiffness: float = 1.0,
    smearing_width: float | None = None,
    quadrature_resolution: int = 16,
    energy_exponent: float = 1.0,
) -> VLSDEMContactResult:
    """Evaluate VLS-DEM volumetric overlap directly on two prepared voxel level-set bodies."""
    if not isinstance(shapes, PreparedLevelSetRigidShapeSet):
        raise TypeError("shapes must be a PreparedLevelSetRigidShapeSet.")
    left_idx = jnp.asarray(left_index, dtype=jnp.int32)
    right_idx = jnp.asarray(right_index, dtype=jnp.int32)
    left_tid = shapes.plan.owner_template_ids[left_idx]
    right_tid = shapes.plan.owner_template_ids[right_idx]

    def sample_template(template: LevelSetShapeTemplatePlan, local_point: Array) -> Array:
        query_pt = local_point + template.center_of_mass
        if isinstance(template.samples, PreparedQuantizedSubgridSDF):
            sdf_query = sample_quantized_subgrid_sdf(template.samples, query_pt[None, :])
            return sdf_query.distance[0].astype(local_point.dtype)
        grid = template.samples.field.grid
        lower = jnp.asarray(grid.address_plan.lower, dtype=local_point.dtype)
        upper = jnp.asarray(grid.address_plan.upper, dtype=local_point.dtype)
        half = 0.5 * (upper - lower) / grid.address_plan.resolution
        margin = jnp.asarray(1.0e-9, dtype=local_point.dtype)
        in_box = jnp.all((query_pt >= lower + half) & (query_pt < upper - half))
        safe_pt = jnp.clip(query_pt, lower + half + margin, upper - half - margin)
        query = template.samples.field.sample_multilinear_with_gradient(safe_pt[None, :])
        return jnp.where(
            in_box & query.stencil_complete[0],
            query.values[0],
            jnp.asarray(1.0e6, dtype=local_point.dtype),
        )

    def sample_by_template(template_id: Array, local_point: Array) -> Array:
        value = jnp.asarray(1.0e6, dtype=local_point.dtype)
        for index, template in enumerate(shapes.plan.templates):
            value = jnp.where(
                template_id == index, sample_template(template, local_point), value
            )
        return value

    def template_half_extents(template: LevelSetShapeTemplatePlan) -> Array:
        node_ext = (
            jnp.max(
                jnp.abs(
                    template.surface_node_positions - template.center_of_mass[None, :]
                ),
                axis=0,
            )
            + 0.5 * template.evidence.spacing
        )
        return jnp.minimum(node_ext, template.bounding_radius).astype(
            kinematics.position.dtype
        )

    all_extents = jnp.stack(
        [template_half_extents(template) for template in shapes.plan.templates], axis=0
    )
    left_ext = all_extents[left_tid]
    right_ext = all_extents[right_tid]
    return evaluate_vls_dem_contact(
        lambda x: sample_by_template(left_tid, x),
        lambda x: sample_by_template(right_tid, x),
        kinematics.position[left_idx],
        kinematics.orientation[left_idx],
        kinematics.position[right_idx],
        kinematics.orientation[right_idx],
        left_ext,
        right_ext,
        stiffness=stiffness,
        smearing_width=smearing_width,
        quadrature_resolution=quadrature_resolution,
        energy_exponent=energy_exponent,
    )


@final
class SurfaceNodeKNNResult(StrictModule):
    """k-nearest surface-node warm-start indices, distances, and coordinates."""

    indices: Array
    distances: Array
    nearest_points: Array
    valid: Array


def knn_surface_node_warm_start(
    surface_nodes: ArrayLike,
    query_points: ArrayLike,
    k: int,
    /,
    *,
    node_mask: ArrayLike | None = None,
) -> SurfaceNodeKNNResult:
    """Select the ``k`` nearest level-set surface nodes for closest-point seeding."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    nodes = jnp.asarray(surface_nodes, dtype=jnp.float64)
    queries = jnp.asarray(query_points, dtype=nodes.dtype)
    if nodes.ndim != 2 or nodes.shape[0] == 0:
        raise ValueError("surface_nodes must have nonempty shape (nodes, dimension).")
    if queries.ndim != 2 or queries.shape[1] != nodes.shape[1]:
        raise ValueError(
            "query_points must have shape (queries, dimension) matching surface_nodes."
        )
    if k > nodes.shape[0]:
        raise ValueError("k cannot exceed the number of surface nodes.")
    if node_mask is None:
        mask = jnp.ones((nodes.shape[0],), dtype=jnp.bool_)
    else:
        mask = jnp.asarray(node_mask, dtype=jnp.bool_)
        if mask.shape != (nodes.shape[0],):
            raise ValueError("node_mask must have shape (nodes,).")

    diff = queries[:, None, :] - nodes[None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    masked_sq = jnp.where(mask[None, :], dist_sq, jnp.inf)
    neg_top_sq, indices = jax.lax.top_k(-masked_sq, k)
    top_sq = -neg_top_sq
    valid = jnp.isfinite(top_sq)
    pos_sq = valid & (top_sq > 0.0)
    distances = jnp.where(pos_sq, jnp.sqrt(jnp.where(pos_sq, top_sq, 1.0)), 0.0)
    nearest_points = nodes[indices]
    return SurfaceNodeKNNResult(
        indices.astype(jnp.int32),
        distances,
        nearest_points,
        valid,
    )


def discrete_gradient_normal_force(
    energy_old: ArrayLike,
    energy_new: ArrayLike,
    delta_old: ArrayLike,
    delta_new: ArrayLike,
    grad_g: ArrayLike,
    /,
    *,
    analytical_derivative: ArrayLike,
    displacement: ArrayLike | None = None,
    tolerance: float = 1.0e-12,
) -> Array:
    """Evaluate the discrete-gradient energy-conserving normal covector ``Q_bar_n``.

    Computes ``((U_new - U_old) / (delta_new - delta_old)) * grad_g`` with the
    exact analytical limit ``analytical_derivative * grad_g`` as
    ``delta_new -> delta_old``. When ``displacement`` (``dx = x_new - x_old``)
    is supplied for nonlinear or non-convex contact gap functions ``g(x)``,
    applies the exact Gonzalez projection so that
    ``dot(Q_bar_n, dx) == U_new - U_old`` to machine precision.
    """
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive.")
    u_old = jnp.asarray(energy_old, dtype=jnp.float64)
    u_new = jnp.asarray(energy_new, dtype=u_old.dtype)
    d_old = jnp.asarray(delta_old, dtype=u_old.dtype)
    d_new = jnp.asarray(delta_new, dtype=u_old.dtype)
    grad = jnp.asarray(grad_g, dtype=u_old.dtype)
    du_exact = jnp.asarray(analytical_derivative, dtype=u_old.dtype)

    d_u = u_new - u_old
    d_delta = d_new - d_old
    non_degenerate = jnp.abs(d_delta) > tol
    safe_d_delta = jnp.where(non_degenerate, d_delta, 1.0)
    scalar_slope = jnp.where(non_degenerate, d_u / safe_d_delta, du_exact)

    if grad.ndim > scalar_slope.ndim:
        q_base = scalar_slope[..., None] * grad
    else:
        q_base = scalar_slope * grad

    if displacement is None:
        return q_base

    dx = jnp.asarray(displacement, dtype=u_old.dtype)
    if dx.shape != q_base.shape:
        raise ValueError("displacement must match grad_g shape.")
    dx_sq = jnp.sum(dx * dx, axis=-1)
    has_step = dx_sq > (tol * tol)
    safe_dx_sq = jnp.where(has_step, dx_sq, 1.0)
    work_error = d_u - jnp.sum(q_base * dx, axis=-1)
    correction = jnp.where(has_step, work_error / safe_dx_sq, 0.0)
    return q_base + correction[..., None] * dx


@final
class DeformableLevelSetPullbackResult(StrictModule):
    """Reference-map total SDF pullback field, gradient, and unit normal."""

    field_value: Array
    reference_point: Array
    reference_gradient: Array
    spatial_gradient: Array
    unit_normal: Array
    inverse_deformation_gradient: Array
    valid: Array


def pullback_deformable_level_set(
    spatial_point: ArrayLike,
    reference_map_inv: Callable[[Array], Array],
    reference_sdf: Callable[[Array], Array],
    /,
    *,
    gradient_tolerance: float = 1.0e-12,
) -> DeformableLevelSetPullbackResult:
    """Pull back a reference SDF through ``X = reference_map_inv(x)`` for deformable grains.

    Computes the exact deformed signed field ``phi(x, t) = phi_0(X(x, t))`` and
    pulled-back spatial normal ``F^{-T} grad phi_0 / ||F^{-T} grad phi_0||``
    where ``F^{-1} = dX/dx``. Supports single points ``(D,)`` and batches
    ``(N, D)``.
    """
    if not callable(reference_map_inv) or not callable(reference_sdf):
        raise TypeError("reference_map_inv and reference_sdf must be callable.")
    tol = float(gradient_tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("gradient_tolerance must be finite and nonnegative.")

    point = jnp.asarray(spatial_point, dtype=jnp.float64)
    if point.ndim not in (1, 2) or point.shape[-1] not in (2, 3):
        raise ValueError("spatial_point must have shape (D,) or (N, D) with D in {2, 3}.")

    def eval_single(x: Array) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        ref_x = jnp.asarray(reference_map_inv(x), dtype=x.dtype)
        f_inv = jnp.asarray(jax.jacfwd(reference_map_inv)(x), dtype=x.dtype)
        phi, ref_grad = jax.value_and_grad(
            lambda r: jnp.asarray(reference_sdf(r), dtype=x.dtype)
        )(ref_x)
        spatial_grad = contract("ji,j->i", f_inv, ref_grad)
        grad_norm = _safe_norm(spatial_grad)
        valid = (
            jnp.isfinite(phi)
            & jnp.all(jnp.isfinite(ref_x))
            & jnp.all(jnp.isfinite(spatial_grad))
            & jnp.all(jnp.isfinite(f_inv))
            & (grad_norm > tol)
        )
        safe_norm = jnp.where(grad_norm > tol, grad_norm, 1.0)
        unit_normal = jnp.where(valid, spatial_grad / safe_norm, 0.0)
        return phi, ref_x, ref_grad, spatial_grad, unit_normal, f_inv, valid

    if point.ndim == 1:
        phi, ref_x, ref_grad, spatial_grad, unit_normal, f_inv, valid = eval_single(point)
    else:
        phi, ref_x, ref_grad, spatial_grad, unit_normal, f_inv, valid = jax.vmap(
            eval_single
        )(point)
    return DeformableLevelSetPullbackResult(
        phi,
        ref_x,
        ref_grad,
        spatial_grad,
        unit_normal,
        f_inv,
        valid,
    )


__all__ = [
    "DeformableLevelSetPullbackResult",
    "LevelSetMassPropertyEvidence",
    "LevelSetShapeTemplatePlan",
    "LevelSetRigidShapeSetPlan",
    "PreparedLevelSetRigidShapeSet",
    "LevelSetPointQueryResult",
    "SurfaceNodeKNNResult",
    "VLSDEMContactResult",
    "discrete_gradient_normal_force",
    "evaluate_level_set_point_query",
    "evaluate_vls_dem_contact",
    "evaluate_vls_dem_voxel_contact",
    "knn_surface_node_warm_start",
    "pullback_deformable_level_set",
]
