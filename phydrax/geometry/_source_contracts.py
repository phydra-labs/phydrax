#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Layer-1 abstract source and meshing contracts consumed by geometry modules."""

from __future__ import annotations

from abc import abstractmethod
from enum import StrEnum
from fractions import Fraction
from typing import Protocol, TYPE_CHECKING

import equinox as eqx

from .._strict import StrictModule
from .._trainable import NonTrainableState


if TYPE_CHECKING:
    import numpy as np
    from jax import Array
    from jax.typing import ArrayLike

    from ..discretization._cell_geometry import CellGeometrySpec
    from ..discretization._cell_mesh import CellMesh, EntitySet
    from ._domain_boundary import MeshingDomainBoundarySource
    from ._global_embedding import GlobalEmbeddingCertificate
    from ._meshing_domain import MeshingDomain
    from ._surface_source_support import (
        PreparedSurfaceSourceSupport,
        SurfaceSourceCharts,
    )


class GeometryAssociationKind(StrEnum):
    BREP = "brep"
    SURFACE = "surface"
    IMPLICIT = "implicit"
    PIECEWISE_LINEAR = "piecewise_linear"
    MAPPED_REFERENCE = "mapped_reference"
    CURVE = "curve"


class GeometrySourceEntityRole(StrEnum):
    """Source stratum role; not inferred from ambient dimension or row position."""

    VERTEX = "vertex"
    EDGE = "edge"
    FACET = "facet"
    REGION = "region"


class GeometryAssociationProvenance(StrEnum):
    """How the rows were established.

    ``PROVIDER``: emitted by the generating mesher. ``LINEAGE``: propagated
    through an exact topology lineage from ``parent_association_id``.
    ``CLASSIFICATION``: derived by geometric classification and projection
    (optionally restricted by classification transfer from the parent).
    """

    PROVIDER = "provider"
    LINEAGE = "lineage"
    CLASSIFICATION = "classification"


class _CertificationInputsView(Protocol):
    """Minimal certification-input surface consumed by geometry material maps."""

    @property
    def fidelity_tolerance(self) -> float | None: ...


class _CertificationReportView(Protocol):
    """Minimal certification-report surface consumed by geometry material maps."""

    @property
    def inputs(self) -> _CertificationInputsView: ...

    @property
    def embedding(self) -> GlobalEmbeddingCertificate | None: ...


class AbstractGeometryAssociation(StrictModule, NonTrainableState):
    """Abstract contract for audited mesh-to-geometry entity associations."""

    association_kind: eqx.AbstractVar[GeometryAssociationKind]
    source_id: eqx.AbstractVar[str]
    source_revision: eqx.AbstractVar[str]
    target_entity_set_id: eqx.AbstractVar[str]
    target_global_ids: eqx.AbstractVar[Array]
    source_entity_ids: eqx.AbstractVar[tuple[str, ...]]
    source_roles: eqx.AbstractVar[tuple[GeometrySourceEntityRole | None, ...]]
    source_occurrence_paths: eqx.AbstractVar[tuple[tuple[str, ...], ...]]
    source_region_sides: eqx.AbstractVar[tuple[tuple[str | None, str | None], ...]]
    source_parameter_intervals: eqx.AbstractVar[
        tuple[tuple[Fraction, Fraction] | None, ...]
    ]
    target_parameter_intervals: eqx.AbstractVar[
        tuple[tuple[Fraction, Fraction] | None, ...]
    ]
    source_boundary_witness_id: eqx.AbstractVar[str | None]
    source_parameter_points: eqx.AbstractVar[tuple[Fraction | None, ...]]
    residuals: eqx.AbstractVar[Array]
    resolved: eqx.AbstractVar[Array]
    ambiguous: eqx.AbstractVar[Array]
    source_dimensions: eqx.AbstractVar[Array]
    source_indices: eqx.AbstractVar[Array]
    parameters: eqx.AbstractVar[Array]
    orientations: eqx.AbstractVar[Array]
    parent_dimensions: eqx.AbstractVar[Array]
    parent_ids: eqx.AbstractVar[Array]
    exact: eqx.AbstractVar[bool]
    provenance: eqx.AbstractVar[GeometryAssociationProvenance]
    parent_association_id: eqx.AbstractVar[str | None]
    association_id: eqx.AbstractVar[str]

    @property
    @abstractmethod
    def complete(self) -> bool:
        raise NotImplementedError

    @property
    @abstractmethod
    def maximum_residual(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def validate_target(self, entity_set: EntitySet, /) -> None:
        raise NotImplementedError

    @abstractmethod
    def target_rows(self, target_global_ids: ArrayLike, /) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def restored_copy(self, /) -> AbstractGeometryAssociation:
        """Rebuild this association through its canonical archive recipe."""
        raise NotImplementedError


class AbstractPiecewiseLinearComplex(StrictModule, NonTrainableState):
    """Abstract contract for an oriented three-dimensional piecewise-linear complex."""

    vertices: eqx.AbstractVar[np.ndarray]
    polygon_offsets: eqx.AbstractVar[np.ndarray]
    polygon_vertices: eqx.AbstractVar[np.ndarray]
    polygon_facets: eqx.AbstractVar[np.ndarray]
    facet_regions: eqx.AbstractVar[np.ndarray]
    segments: eqx.AbstractVar[np.ndarray]
    geometry: eqx.AbstractVar[CellGeometrySpec | None]
    facet_planes: eqx.AbstractVar[np.ndarray | None]
    facet_plane_tolerances: eqx.AbstractVar[np.ndarray | None]
    vertex_ids: eqx.AbstractVar[tuple[str, ...]]
    vertex_occurrence_paths: eqx.AbstractVar[tuple[tuple[str, ...], ...]]
    facet_ids: eqx.AbstractVar[tuple[str, ...]]
    facet_occurrence_paths: eqx.AbstractVar[tuple[tuple[str, ...], ...]]
    segment_ids: eqx.AbstractVar[tuple[str, ...]]
    segment_occurrence_paths: eqx.AbstractVar[tuple[tuple[str, ...], ...]]
    vertex_entity_ids: eqx.AbstractVar[tuple[int, ...]]
    facet_entity_ids: eqx.AbstractVar[tuple[int, ...]]
    region_ids: eqx.AbstractVar[tuple[str, ...]]
    region_occurrence_paths: eqx.AbstractVar[tuple[tuple[str, ...], ...]]
    boundary: eqx.AbstractVar[str]
    cad_source_charts: eqx.AbstractVar[SurfaceSourceCharts | None]
    cad_fidelity_tolerance: eqx.AbstractVar[float | None]
    cad_segment_edge_ids: eqx.AbstractVar[np.ndarray | None]
    complex_id: eqx.AbstractVar[str]

    @abstractmethod
    def rebuild_from_stored(self, /) -> AbstractPiecewiseLinearComplex:
        """Rebuild packed loops and verify their retained scientific identity."""
        raise NotImplementedError

    @abstractmethod
    def validated_cad_ancestry_digest(self, /) -> str:
        """Validate this live CAD PLC and return its original ancestry digest."""
        raise NotImplementedError


class AbstractCoreFacetAuthority(StrictModule, NonTrainableState):
    """Abstract contract for independently bound internal core-facet authority."""

    @abstractmethod
    def validate_restored(self, /) -> None:
        raise NotImplementedError


class AbstractSurfaceSubdivisionBoundarySource(StrictModule, NonTrainableState):
    """Abstract contract for a lineage-proved subdivided surface boundary query."""

    root: eqx.AbstractVar[MeshingDomainBoundarySource]
    support: eqx.AbstractVar[PreparedSurfaceSourceSupport]
    targets: eqx.AbstractVar[tuple[CellMesh, ...]]
    geometry: eqx.AbstractVar[CellGeometrySpec]

    @property
    @abstractmethod
    def domain(self) -> MeshingDomain:
        raise NotImplementedError

    @abstractmethod
    def require_current(self) -> None:
        raise NotImplementedError


class AbstractSurfaceChartBoundarySource(StrictModule, NonTrainableState):
    """Abstract contract for a chart-deformed surface boundary query."""

    if TYPE_CHECKING:

        @property
        def root(
            self,
        ) -> MeshingDomainBoundarySource | AbstractSurfaceSubdivisionBoundarySource: ...
    else:
        root: eqx.AbstractVar[
            MeshingDomainBoundarySource | AbstractSurfaceSubdivisionBoundarySource
        ]
    support: eqx.AbstractVar[PreparedSurfaceSourceSupport]

    @property
    @abstractmethod
    def domain(self) -> MeshingDomain:
        raise NotImplementedError

    @abstractmethod
    def require_target_binding(
        self, mesh: CellMesh, geometry: CellGeometrySpec, /
    ) -> None:
        raise NotImplementedError


class AbstractNativePlcSource(StrictModule, NonTrainableState):
    """Abstract contract for a revision-bound native PLC source authority."""

    source_id: eqx.AbstractVar[str]
    source_revision: eqx.AbstractVar[str]
    if TYPE_CHECKING:

        @property
        def complex(self) -> AbstractPiecewiseLinearComplex: ...
    else:
        complex: eqx.AbstractVar[AbstractPiecewiseLinearComplex]
    binding_id: eqx.AbstractVar[str]

    @abstractmethod
    def validate_restored(self, /) -> None:
        raise NotImplementedError

    @abstractmethod
    def source_entity_key_for_scope(
        self, dimension: int, entity_id: int, /
    ) -> tuple[str, tuple[str, ...]]:
        raise NotImplementedError


class AbstractCellMeshingResult(StrictModule, NonTrainableState):
    """Abstract contract for an accepted meshing result consumed by geometry."""

    mesh: eqx.AbstractVar[CellMesh]
    geometry: eqx.AbstractVar[CellGeometrySpec]
    if TYPE_CHECKING:

        @property
        def associations(self) -> tuple[AbstractGeometryAssociation, ...]: ...
    else:
        associations: eqx.AbstractVar[tuple[AbstractGeometryAssociation, ...]]
    surface_source: eqx.AbstractVar[SurfaceSourceCharts | None]
    if TYPE_CHECKING:

        @property
        def certification(self) -> _CertificationReportView | None: ...
    else:
        certification: eqx.AbstractVar[_CertificationReportView | None]


__all__ = [
    "AbstractCellMeshingResult",
    "AbstractCoreFacetAuthority",
    "AbstractGeometryAssociation",
    "AbstractNativePlcSource",
    "AbstractPiecewiseLinearComplex",
    "AbstractSurfaceChartBoundarySource",
    "AbstractSurfaceSubdivisionBoundarySource",
    "GeometryAssociationKind",
    "GeometryAssociationProvenance",
    "GeometrySourceEntityRole",
]
