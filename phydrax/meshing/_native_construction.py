#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Transient host construction data awaiting canonical scientific acceptance.

These records are not executable plans, persisted results, or compiled numerical
state. A route supplies its actual coordinate geometry and source premises;
canonical acceptance, not construction of these records, establishes validity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from .._physical import SpatialCoordinateContract
    from ..discretization import CellGeometrySpec, CellMesh
    from ..discretization._cell_geometry_validity import (
        CellValidityCertificate,
        ComputedCellValidity,
    )
    from ..discretization._nested_reference_types import ReferenceCellMapWitnesses
    from ..geometry._domain_certification import CoverageDomain, SourceCoverageWitness
    from ..geometry._global_embedding import ValidatedGlobalEmbedding
    from ..geometry._planar_embedding import PlanarEmbedding
    from ..geometry._source_boundary_records import SourceBoundaryQuery
    from ..geometry._source_fidelity import ValidatedSourceFidelityWitness
    from ..geometry._source_fidelity_certificate import SourceFidelityWitness
    from ..geometry._source_identity import _SourceEntityScopes
    from ..geometry._surface_source_support import SurfaceSourceCharts
    from ..geometry.multiregion_surface import MultiRegionSurfaceTopology
    from ..geometry.surface import SurfaceModel
    from ._association import GeometryAssociation
    from ._certification_inputs import ScopedFidelityInput
    from ._certification_schedule import MeshCertificationSchedule
    from ._controls import ProtectedFeature
    from ._dual_extraction import SurfaceQuadFieldEvent
    from ._layer_core_carrier_witness import NativeLayerCoreCarrierWitness
    from ._layer_core_root_geometry import ComputedLayerCoreRoot, LayerCoreRootGeometry
    from ._layer_core_subdivision import OverlapSourceStencils, RefinedColumnCertification
    from ._layer_curving_records import LayerCurvingSourceEvidence
    from ._native_cad_certificate import NativeCadSurfaceWitness
    from ._native_cad_records import NativeCadRecords
    from ._organization import (
        MeshAttribute,
        MeshLabel,
        MeshPatch,
        MeshZone,
        RegionBoundaryEvidence,
    )
    from ._result import MeshingComplianceReport
    from ._scope import MeshingScope
    from ._trace import MeshingStageReport
    from .providers._native_octree_hex import _DeferredOctreeHexProof


@dataclass(frozen=True, slots=True)
class NativeCertificationRequest:
    """Mathematical source premises and obligations for one constructed mesh."""

    schedule: MeshCertificationSchedule
    source_id: str
    source_revision: str
    domain: CoverageDomain | None = None
    cell_regions: np.ndarray | None = None
    fidelity_source: SourceBoundaryQuery | None = None
    fidelity_tolerance: float | None = None
    junction_vertices: ArrayLike | None = None
    scoped_fidelity: tuple[ScopedFidelityInput, ...] = ()
    protected_features: tuple[ProtectedFeature, ...] | None = None
    maximum_normal_deviation: float | None = None
    fidelity_witness: SourceFidelityWitness | None = None
    feature_source: _SourceEntityScopes | None = None
    source_coverage_witness: SourceCoverageWitness | None = None
    # Validity certificates the route already proved (e.g. its layer cells);
    # acceptance reuses their proofs of identical exact cell maps.
    validity_parent: tuple[CellValidityCertificate, ...] = ()
    # The native CAD solid's boundary chart realization (native verifiers).
    native_cad_surface: NativeCadSurfaceWitness | None = None
    # The native CAD solid's curve-edge authority and pole slivers.
    native_cad_records: NativeCadRecords | None = None


@dataclass(frozen=True, slots=True)
class NativeMeshOrganization:
    """Authored physical organization, independent of execution bookkeeping."""

    boundary: SurfaceModel | None = None
    patches: tuple[MeshPatch, ...] = ()
    zones: tuple[MeshZone, ...] = ()
    labels: tuple[MeshLabel, ...] = ()
    attributes: tuple[MeshAttribute, ...] = ()
    associations: tuple[GeometryAssociation, ...] = ()
    region_boundary_evidence: tuple[RegionBoundaryEvidence, ...] = ()
    surface_source: SurfaceSourceCharts | None = None
    # Region-labeled topology of a non-manifold multiregion surface mesh.
    multiregion_surface: MultiRegionSurfaceTopology | None = None


@dataclass(frozen=True, slots=True)
class NativeMeshConstruction:
    """A candidate and its coordinate map, not an accepted meshing result."""

    mesh: CellMesh
    coordinate_contract: SpatialCoordinateContract
    compliance: MeshingComplianceReport
    certification: NativeCertificationRequest
    geometry: CellGeometrySpec = field(kw_only=True)
    organization: NativeMeshOrganization = field(
        default_factory=NativeMeshOrganization, kw_only=True
    )
    stages: tuple[MeshingStageReport, ...] = field(default=(), kw_only=True)
    validated_global_embedding: ValidatedGlobalEmbedding | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    computed_validity: ComputedCellValidity | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    validated_fidelity: tuple[ValidatedSourceFidelityWitness, ...] = field(
        default=(), kw_only=True, repr=False, compare=False
    )
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = field(
        default=(), kw_only=True
    )
    source_mesh: CellMesh | None = field(default=None, kw_only=True)
    source_geometry: CellGeometrySpec | None = field(default=None, kw_only=True)
    surface_quad_field_event: SurfaceQuadFieldEvent | None = field(
        default=None, kw_only=True
    )
    planar_embedding: PlanarEmbedding | None = field(default=None, kw_only=True)
    # Why acceptance has no certifier for this construction; acceptance
    # refuses it with this reason instead of certifying a mesh without witness.
    uncertifiable: str | None = field(default=None, kw_only=True)
    octree_hex_proof: _DeferredOctreeHexProof | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    layer_curving_evidence: LayerCurvingSourceEvidence | None = field(
        default=None, kw_only=True
    )
    layer_core_carrier_witness: NativeLayerCoreCarrierWitness | None = field(
        default=None, kw_only=True
    )
    layer_core_overlap_stencils: OverlapSourceStencils | None = field(
        default=None, kw_only=True
    )
    layer_core_column_certification: RefinedColumnCertification | None = field(
        default=None, kw_only=True
    )
    layer_core_root_geometry: LayerCoreRootGeometry | None = field(
        default=None, kw_only=True
    )
    computed_layer_core_root: ComputedLayerCoreRoot | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


def mesh_scope(
    mesh: CellMesh,
    entity_dimension: int,
    entity_ids: ArrayLike,
    /,
) -> MeshingScope:
    """Bind mesh entity IDs of one topological degree to ``mesh``."""
    from ._scope import MeshingEntityKind, MeshingScope

    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        entity_dimension,
        mesh.entity_set(entity_dimension).entity_set_id,
        np.asarray(entity_ids, dtype=np.int64),
    )
