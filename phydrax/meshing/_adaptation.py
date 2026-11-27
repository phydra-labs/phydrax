#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Typed mesh-adaptation requests, explicit routes, and certified transitions.

`prepare_mesh_adaptation` binds one request to one certified source result under
one explicit `MeshAdaptationRoute` and resolves protection and organization into
route constraints. `execute_mesh_adaptation` runs exactly that route (there is no
automatic provider fallback) and returns the certified target with its complete
lineage, sparse vertex stencil and FE transfer, route evidence, and compliance.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from fractions import Fraction
from functools import cached_property, partial
from math import lcm
from typing import Any, assert_never, final, NamedTuple, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._geometry_predicates import PredicateMode, resolve_host_predicate_mode
from .._model._structure import FiniteElementHPEpochArchiveRecipe
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import CellGeometrySpec, CellMesh, PolyhedralConnectivity
from ..discretization._adaptive_simplex import (
    AdaptiveSimplexPolicy,
    bisection_label_tables,
)
from ..discretization._cell_geometry import (
    CellGeometryRestrictionSource,
    PerCellRestrictedCellGeometryElement,
    ScalarCoordinateElement,
)
from ..discretization._cell_geometry_transition_types import (
    CellGeometryTransition,
    CellGeometryTransitionEvidence,
    exact_linear_combinations,
)
from ..discretization._cell_geometry_validity import (
    cell_geometry_id,
    ValidatedCellValidityParent,
)
from ..discretization._coordinate_enclosure import (
    axes,
    compose_expression,
    coordinate_map_expressions,
    coordinate_reference_chain,
    coordinate_source_basis,
    evaluate_expression,
    expression_equal,
    ExpressionInput,
    linear_combinations,
)
from ..discretization._exact_plc_geometry import ExactPlcCellGeometrySource
from ..discretization._nested_reference import (
    coarsen_reference_cell_maps,
    compose_reference_cell_maps,
    nested_cell_reference_maps,
)
from ..discretization._nested_reference_types import (
    evaluate_reference_chart_arguments,
    exact_reference_cell_vertices,
    exact_reference_vertices,
    freeze_reference_chart_arguments,
    NestedReferenceWitnesses,
    reference_chart_arguments_identity,
    ReferenceCellMapWitnesses,
    ReferenceCellPartition,
    validate_nested_reference_witnesses,
)
from ..discretization._reference_cell import reference_cell_topology
from ..discretization._surface_chart_records import (
    _exact_chart_from_tokens,
    rational_chart_tokens as surface_chart_tokens,
    SurfaceChartWitness,
    SurfaceRootMeshCellBinding,
)
from ..discretization.fem import (
    balanced_hp_refinement_ids,
    coarsen_tensor_hp_cells,
    FiniteElementHPEpoch,
    FiniteElementHPLineage,
    FiniteElementHPRefinementResult,
    FiniteElementTopologyTransfer,
    hp_active_cell_mesh,
    lagrange_element,
    refine_tensor_hp_cells,
)
from ..discretization.finite_volume._unstructured_remap import (
    UnstructuredConservativeRemapPlan,
)
from ..geometry._affine_plc_domain import AffinePlcDomain
from ..geometry._domain_coverage import PiecewiseLinearDomain
from ..geometry._nested_restriction_embedding import NestedRestrictionPremise
from ..geometry._planar_coverage import PlcSourcePointWitness
from ..geometry._source_boundary_records import (
    rational_chart_tokens,
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from ..geometry._source_fidelity import ValidatedSourceFidelityWitness
from ..geometry._source_fidelity_certificate import SourceFidelityWitness
from ..geometry._volume_material_deformation import (
    MaterialReferenceDeclaration,
    VolumeMaterialDeformation,
)
from ..geometry._volume_material_map import VolumeMaterialChain, VolumeMaterialMap
from ..geometry.implicit._analytic_profile import AnalyticImplicitProfile
from ..geometry.implicit._chart_restriction import (
    ImplicitChartPremise,
    ValidatedImplicitChartParent,
)
from ..geometry.implicit._tubular_projection_coverage import (
    TubularProjectionBoundaryWitness,
    TubularProjectionCoverageTransportWitness,
)
from ..linalg import determinant_small_linear, SmallLinearSolvePlan
from ..typing import checked
from ._assembly import MeshPart
from ._association import (
    AssociationTransfer,
    BRepAssociationTransfer,
    GeometryAssociation,
    GeometrySourceEntityRole,
)
from ._association_composition import ComposedAssociationTransfer
from ._association_transfer import propagate_material_association_rows
from ._audit import CellMeshAuditDisposition, CellMeshAuditPolicy
from ._bisection import (
    _SUBDIVISION,
    BisectionCompatibility,
    BisectionEvidence,
    BisectionHierarchy,
    execute_bisection,
)
from ._canonical import canonicalize_cell_mesh, certify_cell_mesh
from ._certification_inputs import (
    MeshCertificationInputs,
    ScopedFidelityInput,
    validate_fidelity_witnesses,
)
from ._device_metric import DeviceMetricEvidence
from ._distribution import (
    MeshDistribution,
    MeshDistributionTransition,
    MeshPartitionPolicy,
    prepare_distribution_transition,
)
from ._implicit_association_transfer import ImplicitAssociationTransfer
from ._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
from ._layer_core_root_geometry import ComputedLayerCoreRoot
from ._lineage import (
    CellMeshTransition,
    EntityLineage,
    EntityLineageKind,
    MeshLineage,
    MeshTransitionKind,
    VertexInterpolationStencil,
)
from ._local_metric import (
    execute_local_metric_adaptation,
    LocalMetricEvidence,
    LocalMetricOutcome,
)
from ._mapped_reference_association import MappedReferenceAssociationTransfer
from ._marker_transfer import transfer_cell_markers, validate_cell_markers
from ._metric import MeshMetricField
from ._mixed_adaptation import (
    _mixed_coarsening_reference_transforms,
    adapt_mixed_mesh,
    MixedAdaptationEvidence,
    MixedAdaptationHierarchy,
    MixedAdaptationOutcome,
    MixedCellContentTransfer,
    MixedCoarseningMap,
    MixedLayerColumns,
)
from ._organization import MeshLabel, MeshPatch, MeshZone, RegionBoundaryEvidence
from ._periodic import (
    periodic_quotient_facet_cell_classes,
    periodic_topology_after_edit,
    PeriodicRefinementEdgeLock,
    require_periodic_geometry_face_maps,
    stage_periodic_refinement_candidate,
    stage_periodic_topology_edit,
)
from ._plc_association_transfer import (
    PlcAssociationTransfer,
    renew_plc_source_point_witness,
)
from ._polyhedral_adaptation import (
    adapt_polyhedral_mesh,
    PolyhedralAdaptationEvidence,
    PolyhedralAdaptationHierarchy,
    PolyhedralAdaptationOperation,
    PolyhedralAdaptationOutcome,
    PolyhedralAdaptationRequest,
    PolyhedralCoverageRenewal,
)
from ._result import CellMeshingResult, MeshingComplianceReport
from ._scope import (
    MeshingEntityKind,
    MeshingScope,
    resolve_mesh_scope,
    resolve_mesh_scope_rows,
)
from ._surface_association_transfer import (
    _curve_edges_with_root_ancestry,
    SurfaceAssociationTransfer,
)
from ._surface_metric import (
    SurfaceMetricGeometryRelation,
    SurfaceMetricOutcome,
    SurfaceMetricStatus,
    target_surface_source,
)
from ._surface_metric_controller import SurfaceMetricController
from ._tetra_metric import (
    execute_tetra_metric_adaptation,
    strict_plain_tetra_metric_noop,
    TetraMetricEvidence,
    TetraMetricOutcome,
    TetraMetricStatus,
)
from ._topology_edit import (
    _exact_stencil_rows,
    assemble_topology_edit,
    bind_periodic_topology_edit,
    CellTopologyEdit,
    entity_keys,
    key_rows,
    nested_reference_witnesses_from_edit,
    reference_cell_maps_from_edit,
)
from .providers._mmg import MmgAdaptationResult, MmgOptions, MmgProvider
from .providers._omega_h import OmegaHAdaptationResult, OmegaHOptions, OmegaHProvider


class MeshAdaptationStatus(StrEnum):
    """Outcome of one executed adaptation.

    ``COMPLETE``: every requested operation was realized (for metric routes the
    unit-mesh criterion holds). ``PARTIAL``: some requested marks were rejected
    (protected entities, ineligible coarsening families); the evidence lists them.
    ``NUMERICAL_STOP``: an unresolved numerical decision prevents completion.
    ``STALLED``: no admissible operation remains while the criterion is unmet.
    ``UNCHANGED``: nothing was applied; the target is the source result itself.
    """

    COMPLETE = "complete"
    PARTIAL = "partial"
    NUMERICAL_STOP = "numerical_stop"
    STALLED = "stalled"
    UNCHANGED = "unchanged"

    @property
    def converged(self) -> bool:
        """Whether the request is fully realized (COMPLETE or UNCHANGED)."""
        return self in (MeshAdaptationStatus.COMPLETE, MeshAdaptationStatus.UNCHANGED)


class MeshAdaptationRoute(StrEnum):
    """Explicit execution route; each request kind admits only its own routes.

    ``NATIVE_BISECTION``: marked Maubach/newest-vertex bisection and coarsening of
    simplex meshes. ``NATIVE_METRIC_2D``: planar triangle metric adaptation (or
    relocation-only r-adaptation). ``DEVICE_BISECTION`` and ``DEVICE_METRIC_2D``:
    the same requests executed as compiled fixed-capacity device passes (see
    `prepare_adaptive_simplex`); device bisection commits the meshes of the host
    bisection route byte for byte. ``MMG`` and ``OMEGA_H``: metric adaptation by
    the configured provider. ``HP``: marked tensor-product h-refinement or
    coarsening of one prepared `FiniteElementHPEpoch`.
    ``NATIVE_METRIC_3D``: native 3D tetrahedral metric adaptation.
    ``NATIVE_METRIC_SURFACE``: source-chart surface metric
    adaptation. ``NATIVE_MIXED``: face-signature-closed mixed-family adaptation.
    ``NATIVE_POLYHEDRAL``: same-region polyhedral edits and site regeneration.
    """

    NATIVE_BISECTION = "native_bisection"
    NATIVE_METRIC_2D = "native_metric_2d"
    NATIVE_METRIC_3D = "native_metric_3d"
    NATIVE_METRIC_SURFACE = "native_metric_surface"
    NATIVE_MIXED = "native_mixed"
    NATIVE_POLYHEDRAL = "native_polyhedral"
    DEVICE_BISECTION = "device_bisection"
    DEVICE_METRIC_2D = "device_metric_2d"
    MMG = "mmg"
    OMEGA_H = "omega_h"
    HP = "hp"


_DEVICE_ROUTES = frozenset(
    (
        MeshAdaptationRoute.DEVICE_BISECTION,
        MeshAdaptationRoute.DEVICE_METRIC_2D,
    )
)


# Relations through which organization membership (patches/zones/labels) is inherited.
_INHERITING_KINDS = np.asarray(
    [
        EntityLineageKind.PRESERVED,
        EntityLineageKind.REFINED_FROM,
        EntityLineageKind.COARSENED_INTO,
        EntityLineageKind.MERGED_INTO,
        EntityLineageKind.COLLAPSED_INTO,
        EntityLineageKind.SWAPPED_FROM,
        EntityLineageKind.RELOCATED,
    ],
    dtype=np.int32,
)


def _identifier_vector(values: ArrayLike, name: str, /) -> np.ndarray:
    identifiers = np.asarray(values)
    if identifiers.size == 0:
        return np.empty((0,), dtype=np.int64)
    if identifiers.ndim != 1 or not np.issubdtype(identifiers.dtype, np.integer):
        raise TypeError(f"{name} must be one integer vector.")
    identifiers = identifiers.astype(np.int64, copy=False)
    if np.any(identifiers < 0) or np.unique(identifiers).size != identifiers.size:
        raise ValueError(f"{name} must be unique and non-negative.")
    return np.sort(identifiers)


def _flag(value: bool, name: str, /) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool.")
    return bool(value)


def _count(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return int(value)


@final
class MarkedMeshAdaptation(StrictModule, NonTrainableState):
    """Source cells marked for refinement and coarsening by global ID.

    ``hierarchy`` carries state from bisection, mixed-family, or HP adaptation.
    ``layer_columns`` carries explicit first-layer and axial-schedule constraints
    for the mixed-family route. ``inherited_cell_markers`` is the explicit
    attribute remap of the bisection routes: it names every source cell MARKER
    attribute, and each is remapped through exact cell ancestry (a refined child
    inherits its parent's value; a coarsened parent requires one value over its
    children).
    """

    refine_cell_ids: Array
    coarsen_cell_ids: Array
    hierarchy: BisectionHierarchy | MixedAdaptationHierarchy | FiniteElementHPEpoch | None
    periodic_edge_lock: PeriodicRefinementEdgeLock | None
    layer_columns: MixedLayerColumns | None
    inherited_cell_markers: tuple[str, ...] = eqx.field(static=True)
    request_id: str = eqx.field(static=True)

    def __init__(
        self,
        refine_cell_ids: ArrayLike = (),
        coarsen_cell_ids: ArrayLike = (),
        /,
        *,
        hierarchy: BisectionHierarchy
        | MixedAdaptationHierarchy
        | FiniteElementHPEpoch
        | None = None,
        periodic_edge_lock: PeriodicRefinementEdgeLock | None = None,
        layer_columns: MixedLayerColumns | None = None,
        inherited_cell_markers: Sequence[str] = (),
    ) -> None:
        refine = _identifier_vector(refine_cell_ids, "refine_cell_ids")
        coarsen = _identifier_vector(coarsen_cell_ids, "coarsen_cell_ids")
        if np.intersect1d(refine, coarsen).size:
            raise ValueError("A cell cannot be marked for refinement and coarsening.")
        if hierarchy is not None and not isinstance(
            hierarchy,
            (BisectionHierarchy, MixedAdaptationHierarchy, FiniteElementHPEpoch),
        ):
            raise TypeError("hierarchy must be a supported adaptation hierarchy or None.")
        if periodic_edge_lock is not None and not isinstance(
            periodic_edge_lock, PeriodicRefinementEdgeLock
        ):
            raise TypeError(
                "periodic_edge_lock must be PeriodicRefinementEdgeLock or None."
            )
        if periodic_edge_lock is not None and not refine.size:
            raise ValueError("A periodic edge lock requires marked refinement cells.")
        if layer_columns is not None and not isinstance(layer_columns, MixedLayerColumns):
            raise TypeError("layer_columns must be MixedLayerColumns or None.")
        if isinstance(inherited_cell_markers, str) or not all(
            isinstance(name, str) and name for name in inherited_cell_markers
        ):
            raise TypeError("inherited_cell_markers must be a sequence of marker names.")
        markers = tuple(sorted(inherited_cell_markers))
        if len(set(markers)) != len(markers):
            raise ValueError("inherited_cell_markers must name each marker once.")
        self.refine_cell_ids = jnp.asarray(refine)
        self.coarsen_cell_ids = jnp.asarray(coarsen)
        self.hierarchy = hierarchy
        self.periodic_edge_lock = periodic_edge_lock
        self.layer_columns = layer_columns
        self.inherited_cell_markers = markers
        identity = {
            "kind": "marked-mesh-adaptation",
            "refine": array_tree_fingerprint(refine),
            "coarsen": array_tree_fingerprint(coarsen),
            "hierarchy": _hierarchy_id(hierarchy),
            "periodic_edge_lock": None
            if periodic_edge_lock is None
            else periodic_edge_lock.lock_id,
        }
        if layer_columns is not None:
            identity["layer_columns"] = layer_columns.columns_id
        if markers:
            identity["inherited_cell_markers"] = markers
        self.request_id = canonical_fingerprint(identity)


@final
class MetricMeshAdaptation(StrictModule, NonTrainableState):
    """Adapt toward a unit mesh of one vertex metric bound to the source vertices.

    ``accepted_minimum_length`` declares the smallest metric edge length the
    request accepts as complete. ``None`` selects the unit band's lower bound
    ``1/sqrt(2)``. A smaller value widens only the completion criterion of
    ``NATIVE_METRIC_3D``: its edits still target the unit band, and the schedule
    stops at the first pass whose measured edges all lie in
    ``[accepted_minimum_length, sqrt(2)]``. Every other route refuses it.
    """

    metric: MeshMetricField
    request_id: str = eqx.field(static=True)
    accepted_minimum_length: float | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        metric: MeshMetricField,
        /,
        *,
        accepted_minimum_length: float | None = None,
    ) -> None:
        if accepted_minimum_length is not None:
            if isinstance(accepted_minimum_length, bool) or not isinstance(
                accepted_minimum_length, (int, float)
            ):
                raise TypeError("accepted_minimum_length must be a real number or None.")
            if not 0.0 < accepted_minimum_length < 1.0 / np.sqrt(2.0):
                raise ValueError(
                    "accepted_minimum_length must lie strictly inside (0, 1/sqrt(2))."
                )
            # A NumPy scalar is canonicalized so the identity payload is one form.
            accepted_minimum_length = float(accepted_minimum_length)
        self.metric = metric
        payload: dict[str, Any] = {
            "kind": "metric-mesh-adaptation",
            "metric": metric.metric_id,
        }
        if accepted_minimum_length is not None:
            payload["accepted_minimum_length"] = accepted_minimum_length
        self.request_id = canonical_fingerprint(payload)
        self.accepted_minimum_length = accepted_minimum_length


@final
class RelocationMeshAdaptation(StrictModule, NonTrainableState):
    """Move vertices toward one vertex metric without changing the topology."""

    metric: MeshMetricField
    request_id: str = eqx.field(static=True)

    @checked
    def __init__(self, metric: MeshMetricField, /) -> None:
        self.metric = metric
        self.request_id = canonical_fingerprint(
            {"kind": "relocation-mesh-adaptation", "metric": metric.metric_id}
        )


MeshAdaptationRequest: TypeAlias = (
    MarkedMeshAdaptation
    | PolyhedralAdaptationRequest
    | MetricMeshAdaptation
    | RelocationMeshAdaptation
)


def _hierarchy_id(
    hierarchy: (
        BisectionHierarchy
        | MixedAdaptationHierarchy
        | PolyhedralAdaptationHierarchy
        | FiniteElementHPEpoch
        | None
    ),
    /,
) -> Any:
    match hierarchy:
        case None:
            return None
        case (
            BisectionHierarchy()
            | MixedAdaptationHierarchy()
            | PolyhedralAdaptationHierarchy()
        ):
            return hierarchy.hierarchy_id
        case FiniteElementHPEpoch():
            return hierarchy.epoch_id
        case _:
            raise TypeError("Unsupported adaptation hierarchy.")


def _provider_options_record(options: MmgOptions | OmegaHOptions | None, /) -> Any:
    match options:
        case None:
            return None
        case MmgOptions():
            return {"mmg": dataclasses.asdict(options)}
        case OmegaHOptions():
            return {"omega_h": options.worker_record()}
        case _:
            raise TypeError("provider_options must be MmgOptions or OmegaHOptions.")


def _check_provider(
    route: MeshAdaptationRoute,
    provider: MmgProvider | OmegaHProvider | None,
    options: MmgOptions | OmegaHOptions | None,
    protected: tuple[MeshingScope, ...],
    distribution: MeshDistribution | None,
    /,
) -> None:
    match route:
        case MeshAdaptationRoute.MMG:
            if not isinstance(provider, MmgProvider) or not isinstance(
                options, (MmgOptions, type(None))
            ):
                raise TypeError("The MMG route requires an MmgProvider and MmgOptions.")
        case MeshAdaptationRoute.OMEGA_H:
            if not isinstance(provider, OmegaHProvider) or not isinstance(
                options, (OmegaHOptions, type(None))
            ):
                raise TypeError(
                    "The OMEGA_H route requires an OmegaHProvider and OmegaHOptions."
                )
            if protected:
                raise ValueError("Omega_h adaptation cannot pin protected scopes.")
        case (
            MeshAdaptationRoute.NATIVE_BISECTION
            | MeshAdaptationRoute.NATIVE_METRIC_2D
            | MeshAdaptationRoute.NATIVE_METRIC_3D
            | MeshAdaptationRoute.NATIVE_METRIC_SURFACE
            | MeshAdaptationRoute.NATIVE_MIXED
            | MeshAdaptationRoute.NATIVE_POLYHEDRAL
            | MeshAdaptationRoute.DEVICE_BISECTION
            | MeshAdaptationRoute.DEVICE_METRIC_2D
            | MeshAdaptationRoute.HP
        ):
            if provider is not None or options is not None:
                raise ValueError("Native routes take no provider or provider options.")
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")
    if distribution is not None and route in (
        MeshAdaptationRoute.MMG,
        MeshAdaptationRoute.OMEGA_H,
    ):
        raise ValueError(
            "Provider remeshing has unknown lineage; it cannot carry a distribution."
        )


def _resolved_predicate_mode(
    route: MeshAdaptationRoute, mode: PredicateMode | None, /
) -> PredicateMode:
    """EXACT for host routes and FILTERED_DEVICE for device routes unless given."""

    device = route in _DEVICE_ROUTES
    if mode is None:
        return PredicateMode.FILTERED_DEVICE if device else PredicateMode.EXACT
    if not isinstance(mode, PredicateMode):
        raise TypeError("predicate_mode must be PredicateMode or None.")
    if device != (mode is PredicateMode.FILTERED_DEVICE):
        raise ValueError(
            "Device routes evaluate FILTERED_DEVICE predicates; host routes require "
            "FILTERED or EXACT predicates."
        )
    return mode


@final
class MeshAdaptationPolicy(StrictModule, NonTrainableState):
    """Route, protection, and execution controls of one adaptation.

    ``route`` is explicit and never replaced by another route. ``protected_scopes``
    (bound like result organization: source mesh ID and numeric version) are never
    split, removed, flipped, or moved; declare periodic boundaries here as well.
    ``compatibility`` decides incompatible initial bisection labels (REJECT, or an
    explicit UNIFORM_REFINEMENT). ``predicate_mode`` certifies geometric decisions
    of the native metric route (EXACT uses meshcore when available, otherwise the
    filtered host predicates whose unresolved signs reject the operation); device
    routes evaluate FILTERED_DEVICE predicates and escalate unresolved signs.
    ``relocation`` enables vertex relocation in metric passes. Native operations
    continue to their mathematical criterion or an explicit unresolved/stalled
    outcome. ``device_policy`` selects an initial execution bucket, not a
    scientific problem-size ceiling. ``distribution`` with ``partition_policy`` carries
    ``association_transfer`` validates source identity, provides entity-class
    evidence for native closure, and propagates target associations through
    lineage. Provider routes accept only the B-Rep adapter and rederive its
    classes on output. Nonconforming HP active meshes require an ``audit_policy``
    that records rather than rejects nonmanifold (hanging) vertices.
    """

    route: MeshAdaptationRoute = eqx.field(static=True)
    protected_scopes: tuple[MeshingScope, ...]
    compatibility: BisectionCompatibility = eqx.field(static=True)
    predicate_mode: PredicateMode = eqx.field(static=True)
    relocation: bool = eqx.field(static=True)
    audit_policy: CellMeshAuditPolicy
    device_policy: AdaptiveSimplexPolicy | None
    provider: MmgProvider | OmegaHProvider | None = eqx.field(static=True)
    provider_options: MmgOptions | OmegaHOptions | None
    distribution: MeshDistribution | None
    partition_policy: MeshPartitionPolicy | None
    association_transfer: AssociationTransfer | None
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        route: MeshAdaptationRoute,
        /,
        *,
        protected_scopes: tuple[MeshingScope, ...] = (),
        compatibility: BisectionCompatibility = BisectionCompatibility.REJECT,
        predicate_mode: PredicateMode | None = None,
        relocation: bool = True,
        audit_policy: CellMeshAuditPolicy | None = None,
        device_policy: AdaptiveSimplexPolicy | None = None,
        provider: MmgProvider | OmegaHProvider | None = None,
        provider_options: MmgOptions | OmegaHOptions | None = None,
        distribution: MeshDistribution | None = None,
        partition_policy: MeshPartitionPolicy | None = None,
        association_transfer: AssociationTransfer | None = None,
    ) -> None:
        if not isinstance(route, MeshAdaptationRoute):
            raise TypeError("route must be MeshAdaptationRoute.")
        protected = tuple(protected_scopes)
        if not all(isinstance(scope, MeshingScope) for scope in protected):
            raise TypeError("protected_scopes must contain MeshingScope values.")
        if not isinstance(compatibility, BisectionCompatibility):
            raise TypeError("compatibility must be BisectionCompatibility.")
        mode = _resolved_predicate_mode(route, predicate_mode)
        if route not in _DEVICE_ROUTES and device_policy is not None:
            raise ValueError("device_policy applies only to device routes.")
        if route in _DEVICE_ROUTES and device_policy is None:
            device_policy = AdaptiveSimplexPolicy()
        if device_policy is not None and not isinstance(
            device_policy, AdaptiveSimplexPolicy
        ):
            raise TypeError("device_policy must be AdaptiveSimplexPolicy or None.")
        relocate = _flag(relocation, "relocation")
        audit = CellMeshAuditPolicy() if audit_policy is None else audit_policy
        if not isinstance(audit, CellMeshAuditPolicy):
            raise TypeError("audit_policy must be CellMeshAuditPolicy or None.")
        if (distribution is None) != (partition_policy is None):
            raise ValueError("distribution and partition_policy are supplied together.")
        if distribution is not None and (
            not isinstance(distribution, MeshDistribution)
            or not isinstance(partition_policy, MeshPartitionPolicy)
        ):
            raise TypeError(
                "distribution must be MeshDistribution with a MeshPartitionPolicy."
            )
        if association_transfer is not None:
            if not isinstance(
                association_transfer,
                (
                    BRepAssociationTransfer,
                    ImplicitAssociationTransfer,
                    SurfaceAssociationTransfer,
                    MappedReferenceAssociationTransfer,
                    NativeLayerCoreAssociationTransfer,
                    ComposedAssociationTransfer,
                    PlcAssociationTransfer,
                ),
            ):
                raise TypeError(
                    "association_transfer must be a supported "
                    "AssociationTransfer adapter or None."
                )
            if (
                _layer_core_transfer_owner(association_transfer) is not None
                and route is not MeshAdaptationRoute.NATIVE_MIXED
            ):
                raise ValueError(
                    "Native layer/core association transfer requires NATIVE_MIXED."
                )
            if route is MeshAdaptationRoute.HP:
                raise ValueError("HP adaptation cannot carry source associations.")
            if route in (
                MeshAdaptationRoute.MMG,
                MeshAdaptationRoute.OMEGA_H,
            ) and not isinstance(association_transfer, BRepAssociationTransfer):
                raise ValueError(
                    "MMG and OMEGA_H routes require BRepAssociationTransfer."
                )
        _check_provider(route, provider, provider_options, protected, distribution)
        self.route = route
        self.protected_scopes = protected
        self.compatibility = compatibility
        self.predicate_mode = mode
        self.relocation = relocate
        self.audit_policy = audit
        self.device_policy = device_policy
        self.provider = provider
        self.provider_options = provider_options
        self.distribution = distribution
        self.partition_policy = partition_policy
        self.association_transfer = association_transfer
        self.policy_id = canonical_fingerprint(
            {
                "kind": "mesh-adaptation-policy",
                "route": route.value,
                "protected": [scope.scope_id for scope in protected],
                "compatibility": compatibility.value,
                "predicate_mode": mode.value,
                "relocation": relocate,
                "audit": audit.policy_id,
                "provider": None if provider is None else type(provider).__name__,
                "provider_options": _provider_options_record(provider_options),
                "distribution": None
                if distribution is None
                else distribution.distribution_id,
                "partition_policy": None
                if partition_policy is None
                else partition_policy.policy_id,
                "association_transfer": None
                if association_transfer is None
                else association_transfer.transfer_id,
            }
        )


class _AdaptationConstraints(NamedTuple):
    """Host constraint arrays resolved once from protection and organization."""

    protected_edge_keys: np.ndarray
    protected_edge_mask: np.ndarray
    protected_vertex_ids: np.ndarray
    fixed_vertex_mask: np.ndarray
    cell_classes: np.ndarray
    facet_classes: np.ndarray
    edge_classes: np.ndarray
    metric_values: np.ndarray


def _selected_rows(mesh: CellMesh, scope: MeshingScope, /) -> np.ndarray:
    return np.flatnonzero(np.asarray(resolve_mesh_scope(mesh, scope).mask))


def _protected_scope_rows(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], dimension: int, /
) -> np.ndarray:
    selected = tuple(
        _selected_rows(mesh, scope)
        for scope in scopes
        if scope.entity_dimension == dimension
    )
    if not selected:
        return np.zeros((0,), dtype=np.int64)
    return np.unique(np.concatenate(selected))


def _closure_rows(
    mesh: CellMesh, dimension: int, rows: np.ndarray, target: int, /
) -> np.ndarray:
    """Rows of the dimension-``target`` entities in the closure of selected rows."""

    for degree in range(dimension, target, -1):
        relation = mesh.topology.incidences[degree - 1].relation
        valid = np.asarray(relation.valid) & np.isin(
            np.asarray(relation.target_indices), rows
        )
        rows = np.unique(np.asarray(relation.source_indices)[valid])
    return rows


def _organization_scopes(source: CellMeshingResult, /) -> tuple[MeshingScope, ...]:
    return tuple(
        value.scope for value in (*source.patches, *source.zones, *source.labels)
    )


def _membership(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], dimension: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse entity-to-scope membership of one dimension, sorted by (row, column).

    Column ``c`` is the ``c``-th scope of ``dimension`` in ``scopes`` order; the
    pairs are the nonzeros of the entities x scopes membership matrix, which is
    never materialized: a reconstructed PLC carries one patch per source
    triangle, so that matrix grows as facets x triangles.
    """

    resolved = resolve_mesh_scope_rows(
        mesh, tuple(scope for scope in scopes if scope.entity_dimension == dimension)
    )
    if not resolved:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    rows = np.concatenate(resolved)
    columns = np.repeat(
        np.arange(len(resolved), dtype=np.int64), [value.size for value in resolved]
    )
    order = np.lexsort((columns, rows))
    return rows[order], columns[order]


def _row_classes(rows: np.ndarray, /) -> np.ndarray:
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    return inverse.reshape((-1,)).astype(np.int64)


def _membership_classes(
    leading: np.ndarray, membership: tuple[np.ndarray, np.ndarray], /
) -> np.ndarray:
    """``_row_classes`` of ``leading`` beside the 0/1 membership columns, kept sparse.

    ``np.unique`` ranks rows lexicographically. Between two membership rows the
    first differing column decides and its 1 ranks higher, so a row's
    membership orders as its ascending column sequence negated, an equal
    shorter prefix lower. Re-ranking (rank, next negated column) once per
    sequence position reproduces the dense inverse exactly in O(rows) memory.
    """

    classes = _row_classes(leading)
    rows, columns = membership
    if rows.size == 0:
        return classes
    position = np.arange(rows.size, dtype=np.int64) - np.searchsorted(rows, rows)
    absent = -int(np.max(columns)) - 1
    for depth in range(int(np.max(position)) + 1):
        at = position == depth
        step = np.full(classes.shape, absent, dtype=np.int64)
        step[rows[at]] = -columns[at]
        classes = _row_classes(np.column_stack((classes, step)))
    return classes


def _cell_classes(mesh: CellMesh, scopes: tuple[MeshingScope, ...], /) -> np.ndarray:
    """One class per distinct (block, cell-organization membership) combination."""

    dimension = mesh.topological_dimension
    membership = _membership(mesh, scopes, dimension)
    if len(mesh.blocks) == 1:
        leading = np.zeros((mesh.entity_set(dimension).count, 1), dtype=np.int64)
        return (
            leading[:, 0]
            if membership[0].size == 0
            else _membership_classes(leading, membership)
        )
    block_ids = np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks]
    )
    block_rows = np.concatenate(
        [
            np.full((block.cell_count,), index, dtype=np.int64)
            for index, block in enumerate(mesh.blocks)
        ]
    )
    cells = key_rows(block_ids[:, None], entity_keys(mesh, dimension))
    return _membership_classes(block_rows[cells][:, None], membership)


def _edge_classes(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], cell_classes: np.ndarray, /
) -> np.ndarray:
    """Planar feature classes: 0 for free interior edges, positive otherwise.

    Boundary edges, region interfaces, and edges of any edge organization are
    features; distinct incident region pairs or memberships are distinct classes.
    Periodic meshes decide boundary and interface status on the quotient: the
    outer boundary of a lifted cover is a representation artifact.
    """

    count = mesh.entity_set(1).count
    if mesh.periodic_topology is not None:
        incident, low, high = periodic_quotient_facet_cell_classes(mesh, cell_classes)
    else:
        relation = mesh.topology.incidences[1].relation
        valid = np.asarray(relation.valid, dtype=np.bool_)
        edges = np.asarray(relation.source_indices)[valid]
        cells = cell_classes[np.asarray(relation.target_indices)[valid]]
        incident = np.bincount(edges, minlength=count)
        low = np.full((count,), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full((count,), -1, dtype=np.int64)
        np.minimum.at(low, edges, cells)
        np.maximum.at(high, edges, cells)
    member_rows, member_columns = _membership(mesh, scopes, 1)
    feature = (incident != 2) | (low != high)
    feature[member_rows] = True
    classes = np.zeros((count,), dtype=np.int64)
    if np.any(feature):
        # Every member row is a feature, so the compaction keeps every pair.
        compact = np.cumsum(feature, dtype=np.int64) - 1
        keys = np.column_stack((incident == 1, low, high)).astype(np.int64)
        classes[feature] = 1 + _membership_classes(
            keys[feature], (compact[member_rows], member_columns)
        )
    return classes


def _metric_rows(mesh: CellMesh, metric: MeshMetricField, /) -> np.ndarray:
    scope = metric.scope
    vertices = mesh.entity_set(0)
    if (
        scope.entity_kind is not MeshingEntityKind.MESH
        or scope.entity_dimension != 0
        or scope.source_id != mesh.mesh_id
        or scope.source_revision != mesh.numeric_version
        or scope.entity_set_id != vertices.entity_set_id
    ):
        raise ValueError("The adaptation metric must be bound to the source vertices.")
    identifiers = np.asarray(scope.entity_ids, dtype=np.int64)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    values = np.asarray(metric.values, dtype=np.float64)
    if np.array_equal(identifiers, vertex_ids) and values.shape[0] == vertex_ids.size:
        aligned = values.copy()
    else:
        rows = key_rows(identifiers[:, None], vertex_ids[:, None])
        if identifiers.size != rows.size or np.any(rows < 0):
            raise ValueError("The adaptation metric must cover every source vertex.")
        aligned = values[rows]
    if aligned.shape[1:] != (mesh.ambient_dimension, mesh.ambient_dimension):
        raise ValueError("The adaptation metric must match the ambient dimension.")
    return aligned


def _resolve_constraints(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    policy: MeshAdaptationPolicy,
    /,
    *,
    computed_layer_root: ComputedLayerCoreRoot | None = None,
) -> _AdaptationConstraints:
    mesh = source.mesh
    dimension = mesh.topological_dimension
    edge_count = mesh.entity_set(1).count
    protected_edges = np.zeros((edge_count,), dtype=np.bool_)
    fixed = np.zeros((mesh.coordinates.shape[0],), dtype=np.bool_)
    for scope in policy.protected_scopes:
        rows = _selected_rows(mesh, scope)
        if scope.entity_dimension >= 1:
            protected_edges[_closure_rows(mesh, scope.entity_dimension, rows, 1)] = True
        fixed[_closure_rows(mesh, scope.entity_dimension, rows, 0)] = True
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    organization = _organization_scopes(source)
    cell_classes = _cell_classes(mesh, organization)
    facet_classes = np.zeros((mesh.entity_set(dimension - 1).count,), dtype=np.int64)
    facet_membership = _membership(mesh, organization, dimension - 1)
    if facet_membership[0].size:
        facet_classes = _membership_classes(facet_classes[:, None], facet_membership)
    edge_codes = np.zeros((edge_count,), dtype=np.int64)
    transfer = policy.association_transfer
    if computed_layer_root is not None:
        if (
            type(transfer) is not NativeLayerCoreAssociationTransfer
            or not source.associations
        ):
            raise ValueError(
                "Computed layer root requires its native-layer association route."
            )
        classes = transfer._classes(source, computed_root=computed_layer_root)
    elif transfer is not None and source.associations:
        classes = transfer.classes(source)
    else:
        classes = None
    if classes is not None:
        # Associated strata define source classes for closure and propagation.
        codes = tuple(np.asarray(level.codes, dtype=np.int64) for level in classes)
        fixed |= classes[0].dimensions == 0
        protected_edges |= ~classes[1].resolved
        cell_classes = _row_classes(np.column_stack((cell_classes, codes[dimension])))
        # Region strata classify cells, not artificial interior feature facets.
        facet_classes = _feature_classes(
            facet_classes,
            np.where(
                classes[dimension - 1].dimensions < dimension,
                1 + codes[dimension - 1],
                0,
            ),
        )
        edge_codes = np.where(classes[1].dimensions < dimension, 1 + codes[1], 0)
    protected_vertex_ids = vertex_ids[fixed]
    fixed[_membership(mesh, organization, 0)[0]] = True
    metric_route = policy.route in (
        MeshAdaptationRoute.NATIVE_METRIC_2D,
        MeshAdaptationRoute.DEVICE_METRIC_2D,
        MeshAdaptationRoute.NATIVE_METRIC_3D,
        MeshAdaptationRoute.NATIVE_METRIC_SURFACE,
    )
    edge_feature_route = policy.route in (
        MeshAdaptationRoute.NATIVE_METRIC_2D,
        MeshAdaptationRoute.DEVICE_METRIC_2D,
        MeshAdaptationRoute.NATIVE_METRIC_SURFACE,
    )
    return _AdaptationConstraints(
        protected_edge_keys=entity_keys(mesh, 1)[protected_edges],
        protected_edge_mask=protected_edges,
        protected_vertex_ids=protected_vertex_ids,
        fixed_vertex_mask=fixed,
        cell_classes=cell_classes,
        facet_classes=facet_classes,
        edge_classes=(
            _feature_classes(_edge_classes(mesh, organization, cell_classes), edge_codes)
            if edge_feature_route
            else np.zeros((edge_count,), dtype=np.int64)
        ),
        metric_values=(
            # ty: ignore[unresolved-attribute]
            _metric_rows(mesh, request.metric)
            if metric_route
            else np.zeros((0, mesh.ambient_dimension, mesh.ambient_dimension))
        ),
    )


def _feature_classes(classes: np.ndarray, cad_codes: np.ndarray, /) -> np.ndarray:
    """Split feature classes by source entity, preserving 0 off declared features."""
    feature = (classes > 0) | (cad_codes > 0)
    result = np.zeros(classes.shape, dtype=np.int64)
    if np.any(feature):
        result[feature] = 1 + _row_classes(np.column_stack((classes, cad_codes))[feature])
    return result


def _cell_ids(mesh: CellMesh, /) -> np.ndarray:
    return np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks]
    )


def _acceptance_audit_policy(
    policy: CellMeshAuditPolicy, inputs: MeshCertificationInputs | None, /
) -> CellMeshAuditPolicy:
    """Keep schedule-required audit checks evaluated under the route's policy."""
    if (
        inputs is None
        or "open_boundary" not in inputs.schedule.required_audit_checks
        or policy.watertight_boundary is not CellMeshAuditDisposition.SKIP
    ):
        return policy
    settings = {
        field.name: getattr(policy, field.name)
        for field in dataclasses.fields(policy)
        if field.name != "policy_id"
    }
    settings["watertight_boundary"] = CellMeshAuditDisposition.REJECT
    return CellMeshAuditPolicy(**settings)


def _require_native_source(
    source: CellMeshingResult,
    transfer: AssociationTransfer | None,
    /,
    *,
    mixed_markers: bool = False,
    inherited_markers: tuple[str, ...] = (),
) -> None:
    if source.attributes:
        if not mixed_markers and inherited_markers != tuple(
            sorted(attribute.name for attribute in source.attributes)
        ):
            raise ValueError("Native adaptation needs an explicit attribute remap.")
        validate_cell_markers(source.mesh, source.attributes)
    elif inherited_markers:
        raise ValueError("The attribute remap names cell markers absent from the source.")
    if source.boundary is not None and not isinstance(
        transfer,
        (ImplicitAssociationTransfer, SurfaceAssociationTransfer, PlcAssociationTransfer),
    ):
        raise ValueError(
            "Native adaptation of a boundary model requires an implicit, surface, or PLC association transfer."
        )
    if not source.associations and source.certification is not None:
        records = source.certification.inputs.native_cad_records
        if records is not None:
            records.require_associations(source.mesh, source.associations)
    if source.associations or source.boundary is not None:
        if transfer is None:
            raise ValueError(
                "Geometry associations require the policy's association_transfer."
            )
        # The exact layer/core adapter validates as the first step of its
        # mandatory classes() call in _resolve_constraints below. Keep one
        # complete validation in this preparation, not two identical replays.
        deferred_to_classes = False
        if mixed_markers and source.associations:
            deferred_to_classes = type(transfer) is NativeLayerCoreAssociationTransfer
        if not deferred_to_classes:
            transfer.validate_source(source)
    if source.coordinate_contract.coordinate_system != "cartesian":
        raise ValueError("Native adaptation requires Cartesian coordinates.")


def _check_marked_source(
    source: CellMeshingResult, request: MarkedMeshAdaptation, /
) -> None:
    identifiers = _cell_ids(source.mesh)
    marked = np.concatenate(
        (np.asarray(request.refine_cell_ids), np.asarray(request.coarsen_cell_ids))
    )
    if not np.all(np.isin(marked, identifiers)):
        raise ValueError("Marked cell IDs are not cells of the source mesh.")


def _require_implicit_surface_metric_source(
    source: CellMeshingResult,
    transfer: AssociationTransfer | None,
    /,
) -> None:
    certification = source.certification
    if certification is None or not isinstance(transfer, ImplicitAssociationTransfer):
        raise ValueError(
            "NATIVE_METRIC_SURFACE without source charts requires implicit source certification and ImplicitAssociationTransfer."
        )
    inputs = certification.inputs
    witness = inputs.fidelity_witness
    profile = transfer.profile
    source_query = inputs.source
    if (
        not isinstance(witness, SourceBoundaryChartWitness)
        or not isinstance(profile, AnalyticImplicitProfile)
        or source_query is None
        or witness.implicit_cell_keys.ndim != 2
        or witness.implicit_cell_keys.shape[1:] != (4,)
        or witness.implicit_root_edge_keys.ndim != 4
        or witness.implicit_root_edge_keys.shape[1:] != (3, 2, 3)
        or witness.implicit_cell_keys.shape[0] == 0
        or witness.implicit_root_edge_keys.shape[0] != witness.implicit_cell_keys.shape[0]
        or witness.source_id != profile.source_id
        or witness.source_revision != profile.source_revision
    ):
        raise ValueError(
            "NATIVE_METRIC_SURFACE without source charts requires an exact implicit root-chart witness and analytic profile."
        )
    witness.require_current(source.mesh, source.geometry, source_query)
    transfer.validate_source(source)


def _has_retained_source_claims(source: CellMeshingResult, /) -> bool:
    if any(
        (
            source.boundary is not None,
            bool(source.patches),
            bool(source.zones),
            bool(source.labels),
            bool(source.attributes),
            bool(source.associations),
            bool(source.region_boundary_evidence),
            source.surface_source is not None,
            source.planar_embedding is not None,
            source.layer_curving_evidence is not None,
        )
    ):
        return True
    if source.certification is None:
        return False
    inputs = source.certification.inputs
    return any(
        (
            inputs.domain is not None,
            inputs.source is not None,
            inputs.cell_regions is not None,
            inputs.fidelity_witness is not None,
            inputs.source_coverage_witness is not None,
            inputs.junction_vertices is not None,
            bool(inputs.protected_features),
            bool(inputs.scoped_fidelity),
            inputs.feature_source is not None,
        )
    )


def _check_route_request(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    policy: MeshAdaptationPolicy,
    /,
) -> None:
    mesh = source.mesh
    kinds = {block.cell_kind for block in mesh.blocks}
    # Host routes treat native 3-simplex blocks as T4; device layouts are T4 only.
    tetrahedra = (
        {"tetrahedron"}
        if policy.route is MeshAdaptationRoute.DEVICE_BISECTION
        else {"tetrahedron", "simplex:3"}
    )
    if (
        isinstance(request, MetricMeshAdaptation)
        and request.accepted_minimum_length is not None
        and policy.route is not MeshAdaptationRoute.NATIVE_METRIC_3D
    ):
        raise ValueError("accepted_minimum_length applies only to NATIVE_METRIC_3D.")
    match policy.route:
        case MeshAdaptationRoute.NATIVE_BISECTION | MeshAdaptationRoute.DEVICE_BISECTION:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, (BisectionHierarchy, type(None))
            ):
                raise TypeError(
                    f"{policy.route.name} requires a marked bisection request."
                )
            if request.layer_columns is not None:
                raise ValueError("layer_columns applies only to NATIVE_MIXED.")
            if kinds != {"triangle"} and not kinds <= tetrahedra:
                raise ValueError(
                    f"{policy.route.name} requires triangle or tetrahedron blocks."
                )
            _require_native_source(
                source,
                policy.association_transfer,
                inherited_markers=request.inherited_cell_markers,
            )
            _check_marked_source(source, request)
        case MeshAdaptationRoute.NATIVE_MIXED:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, (MixedAdaptationHierarchy, type(None))
            ):
                raise TypeError(
                    "NATIVE_MIXED requires marked cells and a mixed-family hierarchy."
                )
            if (
                not kinds.issubset(
                    {"tetrahedron", "simplex:3", "prism", "pyramid", "hexahedron"}
                )
                or mesh.topological_dimension != 3
                or mesh.ambient_dimension != 3
            ):
                raise ValueError(
                    "NATIVE_MIXED requires tetrahedron, prism, pyramid, or hexahedron volume cells."
                )
            if request.inherited_cell_markers:
                raise ValueError(
                    "inherited_cell_markers applies only to the bisection routes."
                )
            _require_native_source(
                source, policy.association_transfer, mixed_markers=True
            )
            _check_marked_source(source, request)
        case MeshAdaptationRoute.NATIVE_METRIC_2D | MeshAdaptationRoute.DEVICE_METRIC_2D:
            if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
                raise TypeError(
                    f"{policy.route.name} requires a metric or relocation request."
                )
            if kinds != {"triangle"} or mesh.ambient_dimension != 2:
                raise ValueError(f"{policy.route.name} requires planar triangle blocks.")
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_METRIC_SURFACE:
            if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
                raise TypeError(
                    "NATIVE_METRIC_SURFACE requires a metric or relocation request."
                )
            if (
                kinds != {"triangle"}
                or mesh.topological_dimension != 2
                or mesh.ambient_dimension != 3
            ):
                raise ValueError(
                    "NATIVE_METRIC_SURFACE requires embedded triangle surface blocks."
                )
            if source.surface_source is None:
                _require_implicit_surface_metric_source(
                    source, policy.association_transfer
                )
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_METRIC_3D:
            if not isinstance(request, MetricMeshAdaptation):
                raise TypeError(f"{policy.route.name} requires a metric request.")
            if (
                not kinds <= tetrahedra
                or mesh.ambient_dimension != 3
                or mesh.topological_dimension != 3
            ):
                raise ValueError(f"{policy.route.name} requires 3D tetrahedron blocks.")
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_POLYHEDRAL:
            if not isinstance(request, PolyhedralAdaptationRequest):
                raise TypeError("NATIVE_POLYHEDRAL requires PolyhedralAdaptationRequest.")
            if (
                mesh.topological_dimension != 3
                or mesh.ambient_dimension != 3
                or not isinstance(mesh.connectivity, PolyhedralConnectivity)
            ):
                raise ValueError(
                    "NATIVE_POLYHEDRAL requires a three-dimensional polyhedral mesh."
                )
            if request.operation is PolyhedralAdaptationOperation.REGENERATE and (
                source.attributes or source.associations
            ):
                successor = request.regeneration_source
                certification = source.certification
                expected = {
                    "power_site_index": "marker",
                    "power_component_index": "marker",
                    "power_site_parent_index": "marker",
                    "power_site_weight": "user",
                }
                if (
                    successor is None
                    or certification is None
                    or source.provider.name != "phydrax-native"
                    or certification.inputs.source_id != successor.source_id
                    or source.boundary is not None
                    or policy.association_transfer is not None
                    or source.mesh.periodic_topology is not None
                ):
                    raise ValueError(
                        "Polyhedral regeneration requires an independently certified native "
                        "source in the successor namespace without boundary or periodic transfer."
                    )
                if (
                    len(source.attributes) != len(expected)
                    or {
                        attribute.name: attribute.role.value
                        for attribute in source.attributes
                    }
                    != expected
                ):
                    raise ValueError(
                        "Native adaptation needs an explicit attribute remap."
                    )
                source_cell_ids = np.sort(_cell_ids(mesh))
                for attribute in source.attributes:
                    if (
                        attribute.scope.entity_dimension != 3
                        or attribute.scope.entity_set_id
                        != mesh.entity_set(3).entity_set_id
                        or not np.array_equal(attribute.scope.entity_ids, source_cell_ids)
                        or attribute.component_shape
                        or attribute.unit is not None
                    ):
                        raise ValueError(
                            "Native power attributes must cover the exact source cells."
                        )
                for association in source.associations:
                    if (
                        association.source_id != certification.inputs.source_id
                        or association.source_revision
                        != certification.inputs.source_revision
                    ):
                        raise ValueError(
                            "Polyhedral regeneration cannot discard another source namespace."
                        )
                if source.coordinate_contract.coordinate_system != "cartesian":
                    raise ValueError("Native adaptation requires Cartesian coordinates.")
            else:
                _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.MMG | MeshAdaptationRoute.OMEGA_H:
            if not isinstance(request, MetricMeshAdaptation):
                raise TypeError("Provider routes require a metric request.")
        case MeshAdaptationRoute.HP:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, FiniteElementHPEpoch
            ):
                raise TypeError("HP requires a marked request with its hp epoch.")
            if request.layer_columns is not None:
                raise ValueError("layer_columns applies only to NATIVE_MIXED.")
            if request.inherited_cell_markers:
                raise ValueError(
                    "inherited_cell_markers applies only to the bisection routes."
                )
            if request.hierarchy.mesh.topology_id != mesh.topology_id:
                raise ValueError("The hp epoch does not describe the source mesh.")
            _require_hp_source_binding(source, request.hierarchy)
            if request.refine_cell_ids.size and request.coarsen_cell_ids.size:
                raise ValueError("One HP adaptation either refines or coarsens.")
            if source.patches or source.zones or source.labels:
                raise ValueError("HP adaptation cannot inherit mesh organization.")
            _require_native_source(source, None)
            _check_marked_source(source, request)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")


@final
class PreparedMeshAdaptation(StrictModule, NonTrainableState):
    """One request bound to one exact source revision under one policy."""

    source: CellMeshingResult
    request: MeshAdaptationRequest
    policy: MeshAdaptationPolicy
    constraints: _AdaptationConstraints
    prior_transition: CellMeshTransition | None
    material_reference: MaterialReferenceDeclaration | None
    prepared_id: str = eqx.field(static=True)

    def __init__(
        self,
        source: CellMeshingResult,
        request: MeshAdaptationRequest,
        policy: MeshAdaptationPolicy,
        constraints: _AdaptationConstraints,
        prior_transition: CellMeshTransition | None = None,
        material_reference: MaterialReferenceDeclaration | None = None,
        /,
    ) -> None:
        self.source = source
        self.request = request
        self.policy = policy
        self.constraints = constraints
        self.prior_transition = prior_transition
        if prior_transition is not None and not isinstance(
            prior_transition, CellMeshTransition
        ):
            raise TypeError("prior_transition must be CellMeshTransition or None.")
        if material_reference is not None:
            if not isinstance(material_reference, MaterialReferenceDeclaration):
                raise TypeError(
                    "material_reference must be MaterialReferenceDeclaration or None."
                )
            if prior_transition is not None and (
                prior_transition.volume_material_chain is not None
                or prior_transition.material_reference is not None
            ):
                raise ValueError(
                    "An explicit material reference seed is mutually exclusive with a prior material chain."
                )
            material_reference = _validate_material_reference_seed(
                source, material_reference
            )
        self.material_reference = material_reference
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-mesh-adaptation",
                "source": source.result_id,
                "request": request.request_id,
                "policy": policy.policy_id,
                "prior_transition": None
                if prior_transition is None
                else prior_transition.transition_id,
                "material_reference": (
                    None
                    if material_reference is None
                    else material_reference.declaration_id
                ),
            }
        )


def _material_layer_chart_parent(
    source: CellMeshingResult, geometry: CellGeometrySpec, /
) -> tuple[CellMesh, CellGeometrySpec] | None:
    """Offer the retained layer root only for an explicitly rooted restriction.

    Matching the declared IDs merely selects the possible owner; the material
    coverage constructor independently re-proves the complete parent maps.
    """
    root = source.layer_core_root_geometry
    restriction = geometry.restriction_source
    if (
        root is None
        or restriction is None
        or restriction.source_topology_id != root.mesh.topology_id
        or restriction.source_geometry_id != cell_geometry_id(root.geometry)
    ):
        return None
    return root.mesh, root.geometry


def _validate_material_reference_seed(
    source: CellMeshingResult,
    reference: MaterialReferenceDeclaration,
    /,
) -> MaterialReferenceDeclaration:
    if not isinstance(reference, MaterialReferenceDeclaration):
        raise TypeError("material_reference must be MaterialReferenceDeclaration.")
    certification = source.certification
    if certification is None or certification.coverage is None:
        raise ValueError("Material reference seeding requires certified source coverage.")
    certification.require_passed()
    coverage = certification.coverage
    rebuilt = MaterialReferenceDeclaration.revalidate(
        reference,
        reference.root_mesh,
        reference.root_geometry,
        reference.source_map,
        reference.root_coverage,
        chart_parent=_material_layer_chart_parent(source, reference.root_geometry),
    )
    if (
        rebuilt.root_mesh.mesh_id != source.mesh.mesh_id
        or rebuilt.root_mesh.topology_id != source.mesh.topology_id
        or cell_geometry_id(rebuilt.root_geometry) != cell_geometry_id(source.geometry)
        or rebuilt.root_coverage.certificate_id != coverage.certificate_id
        or rebuilt.frame_id != source.coordinate_contract.spatial_id
        or rebuilt.source_map.source_id != coverage.source_id
        or rebuilt.source_map.source_revision != coverage.source_revision
        or rebuilt.source_map.domain_id != coverage.domain_id
    ):
        raise ValueError(
            "A material reference seed must bind this exact source, frame and coverage."
        )
    inputs = certification.inputs
    if (inputs.source_id, inputs.source_revision) != (
        rebuilt.source_map.source_id,
        rebuilt.source_map.source_revision,
    ):
        raise ValueError("Material reference source identity differs from certification.")
    if source.geometry.source_map is not None and (
        source.geometry.source_map.source_id != rebuilt.source_map.source_id
        or source.geometry.source_map.source_revision
        != rebuilt.source_map.source_revision
    ):
        raise ValueError(
            "Material reference differs from the represented coordinate source."
        )
    cell_ids = tuple(
        int(identifier)
        for block in source.mesh.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    )
    region_indices = np.asarray(coverage.cell_regions, dtype=np.int64)
    if region_indices.shape != (len(cell_ids),) or np.any(
        (region_indices < 0) | (region_indices >= len(coverage.region_ids))
    ):
        raise ValueError("Certified material region rows do not align with source cells.")
    regions = tuple(coverage.region_ids[int(index)] for index in region_indices)
    if (
        len(rebuilt.cell_entity_ids) != len(cell_ids)
        or len(rebuilt.region_ids) != len(cell_ids)
        or rebuilt.region_ids != regions
    ):
        raise ValueError(
            "Material reference rows do not match certified source cells/regions."
        )
    cell_entity_set_id = source.mesh.entity_set(3).entity_set_id
    candidate_associations = tuple(
        association
        for association in source.associations
        if association.target_entity_set_id == cell_entity_set_id
        and association.source_id == rebuilt.source_map.source_id
        and association.source_revision == rebuilt.source_map.source_revision
    )
    if candidate_associations:
        matched = False
        for association in candidate_associations:
            association_ids = tuple(
                int(value)
                for value in np.asarray(association.target_global_ids, dtype=np.int64)
            )
            if set(association_ids) != set(cell_ids):
                continue
            row_by_id = {
                identifier: row for row, identifier in enumerate(association_ids)
            }
            ordered_rows = tuple(row_by_id[identifier] for identifier in cell_ids)
            if (
                not np.all(
                    np.asarray(association.resolved, dtype=np.bool_)[
                        np.asarray(ordered_rows, dtype=np.int64)
                    ]
                )
                or np.any(
                    np.asarray(association.ambiguous, dtype=np.bool_)[
                        np.asarray(ordered_rows, dtype=np.int64)
                    ]
                )
                or any(
                    association.source_roles[row] is not GeometrySourceEntityRole.REGION
                    for row in ordered_rows
                )
            ):
                continue
            entities = tuple(association.source_entity_ids[row] for row in ordered_rows)
            paths = tuple(
                association.source_occurrence_paths[row] for row in ordered_rows
            )
            if entities == rebuilt.cell_entity_ids and paths == rebuilt.occurrence_paths:
                matched = True
                break
        if not matched:
            raise ValueError(
                "Material reference cells disagree with accepted source-region associations."
            )
    return rebuilt


def prepare_mesh_adaptation(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    /,
    *,
    policy: MeshAdaptationPolicy,
    prior_transition: CellMeshTransition | None = None,
    material_reference: MaterialReferenceDeclaration | None = None,
    _computed_layer_root: ComputedLayerCoreRoot | None = None,
) -> PreparedMeshAdaptation:
    """Validate the route/request pairing and resolve protection and organization."""

    if not isinstance(source, CellMeshingResult):
        raise TypeError("source must be CellMeshingResult.")
    if not isinstance(
        request,
        (
            MarkedMeshAdaptation,
            PolyhedralAdaptationRequest,
            MetricMeshAdaptation,
            RelocationMeshAdaptation,
        ),
    ):
        raise TypeError("request must be a typed mesh-adaptation request.")
    if not isinstance(policy, MeshAdaptationPolicy):
        raise TypeError("policy must be MeshAdaptationPolicy.")
    if _computed_layer_root is not None and (
        type(policy.association_transfer) is not NativeLayerCoreAssociationTransfer
        or not source.associations
        or policy.route
        in (MeshAdaptationRoute.MMG, MeshAdaptationRoute.OMEGA_H, MeshAdaptationRoute.HP)
    ):
        raise ValueError(
            "Computed layer root requires its native-layer association route."
        )
    if prior_transition is not None and not isinstance(
        prior_transition, CellMeshTransition
    ):
        raise TypeError("prior_transition must be CellMeshTransition or None.")
    if material_reference is not None and not isinstance(
        material_reference, MaterialReferenceDeclaration
    ):
        raise TypeError(
            "material_reference must be MaterialReferenceDeclaration or None."
        )
    if (
        material_reference is not None
        and prior_transition is not None
        and (
            prior_transition.volume_material_chain is not None
            or prior_transition.material_reference is not None
        )
    ):
        raise ValueError(
            "An explicit material reference seed is mutually exclusive with a prior material chain."
        )
    if prior_transition is not None:
        prior_target = prior_transition.target
        if (
            prior_target.result_id != source.result_id
            or prior_target.mesh.mesh_id != source.mesh.mesh_id
            or prior_target.mesh.topology_id != source.mesh.topology_id
            or cell_geometry_id(prior_target.geometry)
            != cell_geometry_id(source.geometry)
        ):
            raise ValueError(
                "prior_transition target must be the exact accepted mesh/geometry result."
            )
        chain = prior_transition.volume_material_chain
        if chain is not None:
            # A chain carries its reference; the seed check applies only to
            # transitions that retain a reference without a chain.
            if (
                chain.target_mesh_id != source.mesh.mesh_id
                or chain.target_geometry_id != cell_geometry_id(source.geometry)
            ):
                raise ValueError(
                    "prior_transition material chain is stale for the source result."
                )
        elif prior_transition.material_reference is not None:
            reference = MaterialReferenceDeclaration.revalidate(
                prior_transition.material_reference,
                prior_transition.material_reference.root_mesh,
                prior_transition.material_reference.root_geometry,
                prior_transition.material_reference.source_map,
                prior_transition.material_reference.root_coverage,
                chart_parent=_material_layer_chart_parent(
                    source, prior_transition.material_reference.root_geometry
                ),
            )
            if reference.root_mesh.mesh_id != source.mesh.mesh_id or cell_geometry_id(
                reference.root_geometry
            ) != cell_geometry_id(source.geometry):
                raise ValueError(
                    "A prior material-reference seed must bind the exact current source configuration."
                )
    if policy.route in (MeshAdaptationRoute.MMG, MeshAdaptationRoute.OMEGA_H) and (
        _has_retained_source_claims(source)
        or material_reference is not None
        or (
            prior_transition is not None
            and (
                prior_transition.volume_material_chain is not None
                or prior_transition.material_reference is not None
            )
        )
    ):
        raise ValueError(
            "Provider remeshing has unknown lineage and cannot renew retained source claims."
        )
    source.audit.require_passed()
    _check_route_request(source, request, policy)
    if policy.distribution is not None:
        expected_part = MeshPart(policy.distribution.part.name, source)
        if policy.distribution.part.part_id != expected_part.part_id:
            raise ValueError("Mesh distribution is stale for the accepted source result.")
    match policy.route:
        case (
            MeshAdaptationRoute.NATIVE_BISECTION
            | MeshAdaptationRoute.NATIVE_MIXED
            | MeshAdaptationRoute.NATIVE_METRIC_2D
            | MeshAdaptationRoute.NATIVE_METRIC_3D
            | MeshAdaptationRoute.NATIVE_METRIC_SURFACE
            | MeshAdaptationRoute.DEVICE_BISECTION
            | MeshAdaptationRoute.DEVICE_METRIC_2D
            | MeshAdaptationRoute.NATIVE_POLYHEDRAL
        ):
            constraints = _resolve_constraints(
                source, request, policy, computed_layer_root=_computed_layer_root
            )
        case (
            MeshAdaptationRoute.MMG | MeshAdaptationRoute.OMEGA_H | MeshAdaptationRoute.HP
        ):
            for scope in policy.protected_scopes:
                resolve_mesh_scope(source.mesh, scope)
            constraints = _empty_constraints(source.mesh)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")
    return PreparedMeshAdaptation(
        source, request, policy, constraints, prior_transition, material_reference
    )


def _empty_constraints(mesh: CellMesh, /) -> _AdaptationConstraints:
    empty = np.zeros((0,), dtype=np.int64)
    return _AdaptationConstraints(
        protected_edge_keys=np.zeros((0, 2), dtype=np.int64),
        protected_edge_mask=np.zeros((0,), dtype=np.bool_),
        protected_vertex_ids=empty,
        fixed_vertex_mask=np.zeros((0,), dtype=np.bool_),
        cell_classes=empty,
        facet_classes=empty,
        edge_classes=empty,
        metric_values=np.zeros((0, mesh.ambient_dimension, mesh.ambient_dimension)),
    )


class HPAdaptationEvidence(StrictModule, NonTrainableState):
    """Compact source-bound request inputs and resulting forest transition."""

    source_epoch: FiniteElementHPEpochArchiveRecipe
    refine_cell_ids: Array
    coarsen_cell_ids: Array
    periodic_edge_lock: PeriodicRefinementEdgeLock | None
    protected_scopes: tuple[MeshingScope, ...]
    inherited_cell_markers: tuple[str, ...] = eqx.field(static=True)
    request_id: str = eqx.field(static=True)
    refinement: FiniteElementHPRefinementResult | None
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        request: MarkedMeshAdaptation,
        refinement: FiniteElementHPRefinementResult | None,
        protected_scopes: tuple[MeshingScope, ...],
        /,
    ) -> None:
        from ._model_codec import _hp_epoch_archive_recipe

        if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
            request.hierarchy, FiniteElementHPEpoch
        ):
            raise TypeError("HP adaptation evidence requires its source-bound request.")
        if refinement is not None and not isinstance(
            refinement, FiniteElementHPRefinementResult
        ):
            raise TypeError("HP adaptation evidence has an invalid refinement result.")
        if any(type(scope) is not MeshingScope for scope in protected_scopes):
            raise TypeError("HP adaptation evidence requires canonical protected scopes.")
        self.source_epoch = _hp_epoch_archive_recipe(request.hierarchy)
        self.refine_cell_ids = request.refine_cell_ids
        self.coarsen_cell_ids = request.coarsen_cell_ids
        self.periodic_edge_lock = request.periodic_edge_lock
        self.protected_scopes = protected_scopes
        self.inherited_cell_markers = request.inherited_cell_markers
        self.request_id = request.request_id
        self.refinement = refinement
        identity: dict[str, Any] = {
            "kind": "hp-adaptation-evidence",
            "request": request.request_id,
            "refinement": None if refinement is None else refinement.result_id,
        }
        if protected_scopes:
            identity["protected_scopes"] = [scope.scope_id for scope in protected_scopes]
        self.result_id = canonical_fingerprint(identity)


MeshAdaptationEvidence: TypeAlias = (
    BisectionEvidence
    | LocalMetricEvidence
    | DeviceMetricEvidence
    | TetraMetricEvidence
    | MixedAdaptationEvidence
    | PolyhedralAdaptationEvidence
    | SurfaceMetricOutcome
    | MmgAdaptationResult
    | OmegaHAdaptationResult
    | HPAdaptationEvidence
)


def _evidence_id(evidence: MeshAdaptationEvidence | None, /) -> Any:
    match evidence:
        case None:
            return None
        case SurfaceMetricOutcome():
            return canonical_fingerprint(
                {
                    "kind": "surface-metric-route-evidence",
                    "chart": evidence.geometry.target_chart_witness.witness_id,
                    "evidence": evidence.evidence.evidence_id,
                    "status": evidence.status.value,
                    "passes": evidence.passes,
                    "splits": evidence.splits,
                    "collapses": evidence.collapses,
                    "flips": evidence.flips,
                    "relocations": evidence.relocations,
                }
            )
        case (
            BisectionEvidence()
            | LocalMetricEvidence()
            | DeviceMetricEvidence()
            | TetraMetricEvidence()
            | MixedAdaptationEvidence()
            | PolyhedralAdaptationEvidence()
        ):
            return evidence.evidence_id
        case MmgAdaptationResult() | OmegaHAdaptationResult() | HPAdaptationEvidence():
            return evidence.result_id
        case _:
            raise TypeError("Unsupported adaptation evidence.")


class _StoredAdaptationBinding(NamedTuple):
    """Route, recertified source, and stored prepared identity of a restored result.

    The result does not retain its request or policy, so ``prepared_id`` is
    hashed as stored; every other component is reproved by its owner.
    """

    route: MeshAdaptationRoute
    source: CellMeshingResult
    prepared_id: str


@final
class MeshAdaptationResult(StrictModule, NonTrainableState):
    """Certified target of one executed adaptation with lineage and evidence.

    ``transition``, ``lineage``, ``stencil``, and ``transfer`` are absent when
    the certified target remains the exact source. That source-preserving result
    is ``UNCHANGED`` only when no requested work was refused and no convergence
    criterion remains unmet; it may instead be ``PARTIAL``, ``STALLED``, or
    ``NUMERICAL_STOP``. Provider routes have unknown vertex lineage and therefore no
    stencil or transfer. ``transfer`` maps P1 vertex values only when the vertex
    stencil preserves constants and every target cell has explicit source lineage;
    otherwise field consumers must use their declared transfer policy or retain
    the accepted state. ``metric`` is the target-bound metric of metric routes,
    ``hierarchy`` the state to pass to the next marked request, and
    ``elapsed_seconds`` is the producing run's wall time, outside ``result_id``.
    Model archives do not persist wall time, so a restored result carries
    ``None``.
    """

    status: MeshAdaptationStatus = eqx.field(static=True)
    route: MeshAdaptationRoute = eqx.field(static=True)
    source: CellMeshingResult
    target: CellMeshingResult
    transition: CellMeshTransition | None
    lineage: MeshLineage | None
    stencil: VertexInterpolationStencil | None
    transfer: FiniteElementTopologyTransfer | None
    cell_content_transfer: MixedCellContentTransfer | None
    conservative_remap: UnstructuredConservativeRemapPlan | None
    surface_chart_witness: SourceFidelityWitness | None
    metric: MeshMetricField | None
    compliance: MeshingComplianceReport
    evidence: MeshAdaptationEvidence | None
    hierarchy: (
        BisectionHierarchy
        | MixedAdaptationHierarchy
        | PolyhedralAdaptationHierarchy
        | FiniteElementHPEpoch
        | None
    )
    distribution: MeshDistributionTransition | None
    elapsed_seconds: float | None = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        prepared: PreparedMeshAdaptation | _StoredAdaptationBinding,
        outcome: _RouteOutcome,
        compliance: MeshingComplianceReport,
        distribution: MeshDistributionTransition | None,
        elapsed_seconds: float | None,
        /,
    ) -> None:
        if isinstance(prepared, PreparedMeshAdaptation):
            route, source, prepared_id = (
                prepared.policy.route,
                prepared.source,
                prepared.prepared_id,
            )
        else:
            route, source, prepared_id = prepared
        source_preserved = outcome.target.result_id == source.result_id
        absent = (
            outcome.transition is None
            and outcome.lineage is None
            and outcome.stencil is None
            and outcome.transfer is None
            and outcome.cell_content_transfer is None
            and outcome.conservative_remap is None
            and outcome.surface_chart_witness is None
        )
        if source_preserved != absent:
            raise ValueError(
                "A source-preserving adaptation has no transition or transfer evidence."
            )
        if outcome.status is MeshAdaptationStatus.UNCHANGED and not source_preserved:
            raise ValueError("UNCHANGED must preserve the exact source result.")
        if outcome.transition is not None and (
            outcome.transition.target.result_id != outcome.target.result_id
            # ty: ignore[unresolved-attribute]
            or outcome.transition.lineage.lineage_id != outcome.lineage.lineage_id
        ):
            raise ValueError("The transition must describe the certified target.")
        self.status = outcome.status
        self.route = route
        self.source = source
        self.target = outcome.target
        self.transition = outcome.transition
        self.lineage = outcome.lineage
        self.stencil = outcome.stencil
        self.transfer = outcome.transfer
        self.cell_content_transfer = outcome.cell_content_transfer
        self.conservative_remap = outcome.conservative_remap
        self.surface_chart_witness = outcome.surface_chart_witness
        self.metric = outcome.metric
        self.compliance = compliance
        self.evidence = outcome.evidence
        self.hierarchy = outcome.hierarchy
        self.distribution = distribution
        self.elapsed_seconds = None if elapsed_seconds is None else float(elapsed_seconds)
        self.prepared_id = prepared_id
        self.result_id = canonical_fingerprint(
            {
                "kind": "mesh-adaptation-result",
                "prepared": prepared_id,
                "status": outcome.status.value,
                "target": outcome.target.result_id,
                "transition": None
                if outcome.transition is None
                else outcome.transition.transition_id,
                "transfer": None
                if outcome.transfer is None
                else outcome.transfer.transfer_id,
                "cell_content_transfer": (
                    None
                    if outcome.cell_content_transfer is None
                    else outcome.cell_content_transfer.transfer_id
                ),
                "conservative_remap": (
                    None
                    if outcome.conservative_remap is None
                    else outcome.conservative_remap.plan_id
                ),
                "surface_chart_witness": (
                    None
                    if outcome.surface_chart_witness is None
                    else outcome.surface_chart_witness.witness_id
                ),
                "metric": None if outcome.metric is None else outcome.metric.metric_id,
                "compliance": compliance.report_id,
                "evidence": _evidence_id(outcome.evidence),
                "hierarchy": _hierarchy_id(outcome.hierarchy),
                "distribution": None
                if distribution is None
                else distribution.transition_id,
            }
        )

    @classmethod
    def from_stored_fields(
        cls,
        value: MeshAdaptationResult,
        /,
        *,
        source: CellMeshingResult | None = None,
        target: CellMeshingResult | None = None,
        policy: MeshAdaptationPolicy | None = None,
        request: MarkedMeshAdaptation | None = None,
        geometry_transition: CellGeometryTransition | None = None,
        hierarchy: MixedAdaptationHierarchy | None = None,
        expected_result_id: str | None = None,
        _computed_layer_root: ComputedLayerCoreRoot | None = None,
    ) -> MeshAdaptationResult:
        """Reprove one stored adaptation through its route's restore owner.

        A changed native mixed result was prepared without prior transition or
        seed; it is replayed from independently recertified endpoints, its
        request, policy, geometry transition, and hierarchy, and the trusted
        expected ID that binds the historical request and allocation choices.
        Native and device bisection and metric results restore from their
        stored fields alone (see ``restore_route_adaptation_result``).
        """
        from ._adaptation_restore import (
            restore_mixed_adaptation_result,
            restore_route_adaptation_result,
        )

        if type(value) is not cls:
            raise TypeError("value must be MeshAdaptationResult.")
        if value.route is not MeshAdaptationRoute.NATIVE_MIXED:
            if (
                source is not None
                or target is not None
                or policy is not None
                or request is not None
                or geometry_transition is not None
                or hierarchy is not None
                or expected_result_id is not None
                or _computed_layer_root is not None
            ):
                raise ValueError("Replay inputs apply only to native mixed adaptations.")
            return restore_route_adaptation_result(value)
        if (
            source is None
            or target is None
            or policy is None
            or request is None
            or geometry_transition is None
            or hierarchy is None
            or expected_result_id is None
        ):
            raise ValueError(
                "A native mixed adaptation restores only from its independent replay inputs."
            )
        return restore_mixed_adaptation_result(
            value,
            source=source,
            target=target,
            policy=policy,
            request=request,
            geometry_transition=geometry_transition,
            hierarchy=hierarchy,
            expected_result_id=expected_result_id,
            computed_layer_root=_computed_layer_root,
        )


class _RouteOutcome(NamedTuple):
    status: MeshAdaptationStatus
    target: CellMeshingResult
    transition: CellMeshTransition | None
    lineage: MeshLineage | None
    stencil: VertexInterpolationStencil | None
    transfer: FiniteElementTopologyTransfer | None
    metric: MeshMetricField | None
    evidence: MeshAdaptationEvidence | None
    hierarchy: (
        BisectionHierarchy
        | MixedAdaptationHierarchy
        | PolyhedralAdaptationHierarchy
        | FiniteElementHPEpoch
        | None
    )
    cell_content_transfer: MixedCellContentTransfer | None = None
    conservative_remap: UnstructuredConservativeRemapPlan | None = None
    surface_chart_witness: SourceFidelityWitness | None = None


def _unchanged(
    prepared: PreparedMeshAdaptation,
    evidence: MeshAdaptationEvidence | None,
    hierarchy: (
        BisectionHierarchy
        | MixedAdaptationHierarchy
        | PolyhedralAdaptationHierarchy
        | FiniteElementHPEpoch
        | None
    ),
    /,
    *,
    status: MeshAdaptationStatus = MeshAdaptationStatus.UNCHANGED,
) -> _RouteOutcome:
    return _RouteOutcome(
        status, prepared.source, None, None, None, None, None, evidence, hierarchy
    )


def _p1_vertex_measures(mesh: CellMesh, /) -> np.ndarray:
    """Integral of every P1 hat function: each simplex measure over its vertices."""

    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    measures = np.zeros((coordinates.shape[0],), dtype=np.float64)
    dimension = mesh.topological_dimension
    plan = SmallLinearSolvePlan(dimension)
    factorial = float(np.prod(np.arange(1, dimension + 1)))
    for block in mesh.blocks:
        cells = np.asarray(block.vertices, dtype=np.int64)
        edges = coordinates[cells[:, 1:]] - coordinates[cells[:, :1]]
        gram = edges @ np.swapaxes(edges, 1, 2)
        volume = (
            np.sqrt(np.maximum(np.asarray(determinant_small_linear(plan, gram)), 0.0))
            / factorial
        )
        np.add.at(
            measures,
            cells.reshape((-1,)),
            np.repeat(volume / cells.shape[1], cells.shape[1]),
        )
    return measures


def _inherited_ids(scope: MeshingScope, record: EntityLineage, /) -> np.ndarray:
    """Target IDs inheriting one organization scope through one lineage record.

    COLLAPSED_INTO sources are non-dominant: a target with any other inheriting
    relation takes its membership from those; otherwise the collapsed sources
    decide. Mixed membership among deciding sources is a route error.
    """

    kinds = np.asarray(record.relation_kinds, dtype=np.int32)
    inheriting = np.isin(kinds, _INHERITING_KINDS)
    targets = np.asarray(record.target_global_ids, dtype=np.int64)[inheriting]
    members = np.isin(
        np.asarray(record.source_global_ids, dtype=np.int64)[inheriting],
        np.asarray(scope.entity_ids, dtype=np.int64),
    )
    collapsed = kinds[inheriting] == EntityLineageKind.COLLAPSED_INTO
    unique, inverse = np.unique(targets, return_inverse=True)
    dominant = np.bincount(inverse, weights=~collapsed, minlength=unique.size) > 0
    deciding = ~collapsed | ~dominant[inverse]
    total = np.bincount(inverse, weights=deciding, minlength=unique.size)
    member = np.bincount(inverse, weights=deciding & members, minlength=unique.size)
    if np.any((member > 0) & (member < total)):
        raise ValueError(
            "Adaptation merged entities of different organization membership."
        )
    return unique[(member > 0) & (member == total)]


def _inherited_scope(
    scope: MeshingScope, lineage: MeshLineage, target: CellMesh, name: str, /
) -> MeshingScope:
    dimension = scope.entity_dimension
    identifiers = _inherited_ids(scope, lineage.entity_lineage(dimension))
    if identifiers.size == 0:
        raise ValueError(f"Adaptation removed every entity of organization {name!r}.")
    return MeshingScope(
        target.mesh_id,
        target.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        target.entity_set(dimension).entity_set_id,
        identifiers,
    )


def _inherited_organization(
    source: CellMeshingResult, target: CellMesh, lineage: MeshLineage, /
) -> tuple[
    tuple[MeshPatch, ...],
    tuple[MeshZone, ...],
    tuple[MeshLabel, ...],
    tuple[RegionBoundaryEvidence, ...],
]:
    zone_ids = {}
    zones = []
    for zone in source.zones:
        inherited = MeshZone(
            zone.name,
            zone.role,
            _inherited_scope(zone.scope, lineage, target, zone.name),
            material_id=zone.material_id,
            region_role=zone.region_role,
        )
        zone_ids[zone.zone_id] = inherited.zone_id
        zones.append(inherited)
    patches = tuple(
        MeshPatch(
            patch.name,
            _inherited_scope(patch.scope, lineage, target, patch.name),
            connected=patch.connected,
            adjacent_zone_ids=tuple(zone_ids[value] for value in patch.adjacent_zone_ids),
            source_adjacent_region_ids=patch.source_adjacent_region_ids,
            source_adjacent_region_occurrence_paths=(
                patch.source_adjacent_region_occurrence_paths
            ),
        )
        for patch in source.patches
    )
    labels = tuple(
        MeshLabel(label.name, _inherited_scope(label.scope, lineage, target, label.name))
        for label in source.labels
    )
    patch_ids = {
        original.patch_id: inherited.patch_id
        for original, inherited in zip(source.patches, patches, strict=True)
    }
    label_by_source = {
        original.label_id: inherited
        for original, inherited in zip(source.labels, labels, strict=True)
    }
    boundaries = tuple(
        RegionBoundaryEvidence(
            target,
            evidence.source_scope,
            evidence.source_region_id,
            evidence.control_id,
            evidence.material_id,
            evidence.role,
            label_by_source[evidence.boundary_label.label_id],
            tuple(
                (patch_ids[identifier], side) for identifier, side in evidence.patch_sides
            ),
            source_occurrence_path=evidence.source_occurrence_path,
        )
        for evidence in source.region_boundary_evidence
    )
    return patches, tuple(zones), labels, boundaries


def _identity_lineage(source: CellMesh, target: CellMesh, /) -> MeshLineage:
    """Bind unchanged entity IDs across one coordinate-only mesh epoch."""
    if source.topology_id != target.topology_id:
        raise ValueError("Identity lineage requires unchanged mesh topology.")
    records = []
    for dimension in range(source.topological_dimension + 1):
        source_set, target_set = (
            source.entity_set(dimension),
            target.entity_set(dimension),
        )
        source_ids = np.asarray(source_set.entity_ids, dtype=np.int64)
        target_ids = np.asarray(target_set.entity_ids, dtype=np.int64)
        if not np.array_equal(source_ids, target_ids):
            raise ValueError("Coordinate-only transitions must preserve every entity ID.")
        records.append(
            EntityLineage(
                dimension,
                source_set.entity_set_id,
                target_set.entity_set_id,
                source_ids,
                target_ids,
                np.full(
                    source_ids.shape, int(EntityLineageKind.PRESERVED), dtype=np.int32
                ),
            )
        )
    return MeshLineage(source.topology_id, target.topology_id, tuple(records))


def _transition_regions(
    source_inputs: MeshCertificationInputs,
    target: CellMesh,
    lineage: MeshLineage,
    /,
) -> np.ndarray | None:
    """Reassign every target cell from complete, same-material source lineage."""
    if source_inputs.domain is None:
        return None
    if source_inputs.cell_regions is None:
        raise ValueError("A retained source domain has no material assignments.")
    source_regions = dict(
        zip(
            np.asarray(source_inputs.cell_global_ids, dtype=np.int64).tolist(),
            np.asarray(source_inputs.cell_regions, dtype=np.int64).tolist(),
            strict=True,
        )
    )
    target_ids = np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in target.blocks]
    )
    contributions: dict[int, list[int]] = {}
    relation = lineage.entity_lineage(target.topological_dimension)
    for source_id, target_id, kind in zip(
        np.asarray(relation.source_global_ids, dtype=np.int64),
        np.asarray(relation.target_global_ids, dtype=np.int64),
        np.asarray(relation.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        if int(kind) not in _INHERITING_KINDS:
            continue
        try:
            region = source_regions[int(source_id)]
        except KeyError as error:
            raise ValueError(
                "Cell lineage names a cell outside retained source regions."
            ) from error
        contributions.setdefault(int(target_id), []).append(region)
    assignments = np.empty(target_ids.shape, dtype=np.int64)
    for row, identifier in enumerate(target_ids.tolist()):
        values = contributions.get(int(identifier), ())
        if not values:
            raise ValueError(
                f"Target cell {identifier} has no source region ancestry; source coverage cannot be retained."
            )
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Target cell {identifier} merges different source regions.")
        assignments[row] = values[0]
    return assignments


def _transition_junctions(
    source_inputs: MeshCertificationInputs,
    target: CellMesh,
    lineage: MeshLineage,
    /,
) -> np.ndarray | None:
    if source_inputs.junction_vertices is None:
        return None
    wanted = set(int(value) for value in np.asarray(source_inputs.junction_vertices))
    relation = lineage.entity_lineage(0)
    targets = {
        int(target_id)
        for source_id, target_id, kind in zip(
            np.asarray(relation.source_global_ids, dtype=np.int64),
            np.asarray(relation.target_global_ids, dtype=np.int64),
            np.asarray(relation.relation_kinds, dtype=np.int32),
            strict=True,
        )
        if int(source_id) in wanted and int(kind) in _INHERITING_KINDS
    }
    if len(targets) != len(wanted):
        raise ValueError("A declared source junction lost its target vertex ancestry.")
    target_ids = set(int(value) for value in np.asarray(target.vertex_global_ids))
    if not targets <= target_ids:
        raise ValueError("A declared source junction maps outside the target mesh.")
    return np.asarray(sorted(targets), dtype=np.int64)


def _piecewise_linear_geometry(mesh: CellMesh, geometry: CellGeometrySpec, /) -> bool:
    """Recognize an actual P1 map by exact represented coordinate expressions."""
    try:
        elements, routes, coefficients = geometry.resolve(mesh)
        points = np.asarray(coefficients, dtype=np.float64)
        mesh_points = np.asarray(mesh.coordinates, dtype=np.float64)
        shared_bank = np.array_equal(points, mesh_points)
        for block, element, route in zip(mesh.blocks, elements, routes, strict=True):
            if not isinstance(element, ScalarCoordinateElement):
                return False
            nodal = lagrange_element(block.cell_kind, 1)
            vertices = np.asarray(block.vertices)
            rows = np.asarray(route)
            if element is nodal:
                # The nodal coefficients uniquely determine this P1 map.
                if not (shared_bank and np.array_equal(rows, vertices)) and (
                    not np.array_equal(points[rows], mesh_points[vertices])
                ):
                    return False
                continue
            linear = coordinate_source_basis(nodal)
            for row, route_row in enumerate(rows):
                actual = coordinate_map_expressions(
                    element, points[route_row], cell_row=row
                )
                corner_points = mesh_points[vertices[row]]
                expected = linear_combinations(
                    linear,
                    tuple(
                        tuple(Fraction(float(value)) for value in corner_points[:, axis])
                        for axis in range(mesh.ambient_dimension)
                    ),
                )
                if any(
                    not expression_equal(left, right)
                    for left, right in zip(actual, expected, strict=True)
                ):
                    return False
    except (TypeError, ValueError, NotImplementedError):
        return False
    return True


def _same_volume_boundary_geometry(source: CellMesh, target: CellMesh, /) -> bool:
    if (
        source.topological_dimension != 3
        or target.topological_dimension != 3
        or source.topology_id != target.topology_id
    ):
        return False
    source_mask = np.asarray(
        source.topology.entities(0).subset("boundary").mask, dtype=np.bool_
    )
    target_mask = np.asarray(
        target.topology.entities(0).subset("boundary").mask, dtype=np.bool_
    )
    source_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    source_boundary = source_ids[source_mask]
    target_boundary = target_ids[target_mask]
    if not np.array_equal(np.sort(source_boundary), np.sort(target_boundary)):
        return False
    source_rows = {int(identifier): row for row, identifier in enumerate(source_ids)}
    target_rows = {int(identifier): row for row, identifier in enumerate(target_ids)}
    source_coordinates = np.asarray(source.coordinates, dtype=np.float64)
    target_coordinates = np.asarray(target.coordinates, dtype=np.float64)
    return all(
        np.array_equal(
            source_coordinates[source_rows[int(identifier)]],
            target_coordinates[target_rows[int(identifier)]],
        )
        for identifier in source_boundary
    )


def _reference_map_rows(
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    validated: bool = False,
) -> dict[int, tuple[ReferenceCellMapWitnesses, int, tuple[tuple[Fraction, ...], ...]]]:
    """Exact corner rows by target cell ID.

    ``validated`` states that the caller has just validated these witnesses and
    each carries its exact bank, which is then read instead of re-validated.
    """
    result = {}
    for witness in reference_maps:
        exact = (
            witness.source_reference_exact_vertices
            if validated and witness.source_reference_exact_vertices is not None
            else exact_reference_cell_vertices(witness)
        )
        for row, identifier in enumerate(
            np.asarray(witness.target_cell_ids, dtype=np.int64).tolist()
        ):
            if identifier in result:
                raise ValueError("Reference maps assign one target cell more than once.")
            result[identifier] = (witness, row, exact[row])
    return result


def _reference_chart_basis(cell_kind: str, /) -> tuple[Any, ...]:
    return coordinate_source_basis(lagrange_element(cell_kind, 1))


def _reference_chart_from_basis(
    basis: tuple[Any, ...],
    points: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[Any, ...]:
    if len(basis) != len(points):
        raise ValueError(
            "Exact reference map corners do not match the target cell basis."
        )
    dimension = len(points[0])
    return exact_linear_combinations(
        basis,
        tuple(tuple(point[axis] for point in points) for axis in range(dimension)),
    )


def _reference_chart_expressions(
    cell_kind: str,
    points: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[Any, ...]:
    return _reference_chart_from_basis(_reference_chart_basis(cell_kind), points)


def _available_reference_maps(
    source: CellMesh,
    target: CellMesh,
    edit: CellTopologyEdit,
    /,
) -> tuple[ReferenceCellMapWitnesses, ...]:
    dimension = source.topological_dimension
    relation = next(
        (value for value in edit.relations if value.dimension == dimension), None
    )
    if relation is None:
        raise ValueError(
            "Topology edit has no top-cell lineage for exact reference maps."
        )
    source_rows = {
        int(identifier): (block, row)
        for block in source.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    target_kinds = {
        int(identifier): block.cell_kind
        for block in target.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    source_kinds = {
        int(identifier): block.cell_kind
        for block in source.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    refinement = nested_reference_witnesses_from_edit(source, target, edit)
    refined = {}
    if refinement is not None:
        exact_rows = exact_reference_vertices(refinement)
        refined = {
            int(target_id): (int(source_id), exact)
            for target_id, source_id, exact in zip(
                np.asarray(refinement.fine_cell_ids, dtype=np.int64),
                np.asarray(refinement.coarse_cell_ids, dtype=np.int64),
                exact_rows,
                strict=True,
            )
        }
    target_vertex_ids = np.asarray(edit.vertex_global_ids, dtype=np.int64)
    stencil_sources = np.asarray(edit.stencil_sources, dtype=np.int64)
    stencil_weights = np.asarray(edit.stencil_weights, dtype=np.float64)
    stencil_valid = np.asarray(edit.stencil_valid, dtype=np.bool_)
    vertex_rows = {
        int(identifier): row for row, identifier in enumerate(target_vertex_ids)
    }
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    grouped: dict[
        tuple[str, str], list[tuple[int, int, tuple[tuple[Fraction, ...], ...]]]
    ] = {}
    source_keys = np.asarray(relation.source_keys, dtype=np.int64)
    target_keys = np.asarray(relation.target_keys, dtype=np.int64)
    kinds = np.asarray(relation.kinds, dtype=np.int32)
    target_rows = {
        int(identifier): (block, row)
        for block in target.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    for source_id_raw, target_id_raw, kind in zip(
        source_keys[:, 0], target_keys[:, 0], kinds, strict=True
    ):
        source_id, target_id = int(source_id_raw), int(target_id_raw)
        if int(kind) == int(EntityLineageKind.REFINED_FROM):
            mapped = refined.get(target_id)
            if mapped is None or mapped[0] != source_id:
                raise ValueError(
                    "Refined cell lineage has no exact nested reference map."
                )
            exact = mapped[1]
        elif int(kind) in (
            int(EntityLineageKind.PRESERVED),
            int(EntityLineageKind.RELOCATED),
        ):
            source_owner = source_rows.get(source_id)
            target_owner = target_rows.get(target_id)
            if source_owner is None or target_owner is None:
                raise ValueError("Preserved cell lineage names an absent endpoint cell.")
            source_block, source_row = source_owner
            target_block, target_row = target_owner
            if target_block.cell_kind != source_block.cell_kind:
                raise ValueError(
                    "Preserved cell lineage changes its reference-cell family."
                )
            source_topology = reference_cell_topology(source_block.cell_kind)
            source_global_vertices = source_vertex_ids[
                np.asarray(source_block.vertices[source_row], dtype=np.int64)
            ]
            source_slots = {
                int(identifier): row
                for row, identifier in enumerate(source_global_vertices)
            }
            target_global_vertices = np.asarray(target.vertex_global_ids, dtype=np.int64)[
                np.asarray(target_block.vertices[target_row], dtype=np.int64)
            ]
            exact_points = []
            for vertex_id in target_global_vertices.tolist():
                stencil_row = vertex_rows.get(int(vertex_id))
                if stencil_row is None:
                    raise ValueError(
                        "Preserved cell corner lacks its exact vertex stencil."
                    )
                active = stencil_valid[stencil_row]
                active_ids = stencil_sources[stencil_row, active]
                active_weights = stencil_weights[stencil_row, active]
                accumulated = [Fraction(0) for _ in source_global_vertices]
                for active_id, weight in zip(active_ids, active_weights, strict=True):
                    slot = source_slots.get(int(active_id))
                    if slot is None:
                        raise ValueError(
                            "Preserved vertex ancestry escapes its source cell."
                        )
                    accumulated[slot] += Fraction(float(weight))
                if sum(accumulated, Fraction(0)) != 1:
                    raise ValueError("Preserved vertex stencils must sum exactly to one.")
                exact_points.append(
                    tuple(
                        sum(
                            (
                                accumulated[corner]
                                * Fraction(float(source_topology.vertices[corner][axis]))
                                for corner in range(len(source_global_vertices))
                            ),
                            Fraction(0),
                        )
                        for axis in range(dimension)
                    )
                )
            exact = tuple(exact_points)
        else:
            continue
        target_kind = target_kinds.get(target_id)
        source_kind = source_kinds.get(source_id)
        if target_kind is None or source_kind is None:
            raise ValueError("Exact reference maps name cells outside an endpoint mesh.")
        grouped.setdefault((target_kind, source_kind), []).append(
            (target_id, source_id, exact)
        )
    # Cells outside the edit keep their stable ID and corners: identity charts.
    related = {int(value) for value in target_keys[:, 0]}
    target_vertex_table = np.asarray(target.vertex_global_ids, dtype=np.int64)
    for target_block in target.blocks:
        target_cells = np.asarray(target_block.vertices, dtype=np.int64)
        for row, identifier in enumerate(
            np.asarray(target_block.global_ids, dtype=np.int64).tolist()
        ):
            source_owner = source_rows.get(int(identifier))
            if int(identifier) in related or source_owner is None:
                continue
            source_block, source_row = source_owner
            if source_block.cell_kind != target_block.cell_kind or not np.array_equal(
                source_vertex_ids[np.asarray(source_block.vertices[source_row])],
                target_vertex_table[target_cells[row]],
            ):
                continue
            grouped.setdefault(
                (target_block.cell_kind, source_block.cell_kind), []
            ).append(
                (
                    int(identifier),
                    int(identifier),
                    _fraction_reference_corners(target_block.cell_kind),
                )
            )
    result = []
    for (target_kind, source_kind), rows in sorted(grouped.items()):
        rows.sort(key=lambda value: value[0])
        exact = tuple(value[2] for value in rows)
        execution = np.asarray(
            [[[float(value) for value in point] for point in cell] for cell in exact],
            dtype=np.float64,
        )
        witness = ReferenceCellMapWitnesses(
            np.asarray([value[0] for value in rows], dtype=np.int64),
            np.asarray([value[1] for value in rows], dtype=np.int64),
            target_kind,
            source_kind,
            execution,
            exact,
        )
        exact_reference_cell_vertices(witness)
        result.append(witness)
    return tuple(result)


def _bisection_coarsening_witness(
    source: CellMesh,
    target: CellMesh,
    edit: CellTopologyEdit,
    hierarchy: BisectionHierarchy | None,
    /,
) -> NestedReferenceWitnesses | None:
    """Compose exact bisection midpoint ancestry from active leaves to restored parents."""
    if hierarchy is None:
        return None
    if (
        hierarchy.dimension != source.topological_dimension
        or source.topological_dimension not in (2, 3)
    ):
        raise ValueError(
            "Bisection hierarchy dimension differs from its coarsening mesh."
        )
    relation = next(
        (
            value
            for value in edit.relations
            if value.dimension == source.topological_dimension
        ),
        None,
    )
    if relation is None:
        raise ValueError("Coarsening topology edit lacks top-cell lineage.")
    source_ids = np.asarray(relation.source_keys, dtype=np.int64)[:, 0]
    target_ids = np.asarray(relation.target_keys, dtype=np.int64)[:, 0]
    kinds = np.asarray(relation.kinds, dtype=np.int32)
    selected = kinds == int(EntityLineageKind.COARSENED_INTO)
    if not np.any(selected):
        return None
    fine_to_coarse = {
        int(fine): int(coarse)
        for fine, coarse in zip(source_ids[selected], target_ids[selected], strict=True)
    }
    if len(fine_to_coarse) != int(np.count_nonzero(selected)):
        raise ValueError("A coarsened source cell maps to more than one target parent.")
    records = {
        int(parent): row
        for row, parent in enumerate(
            np.asarray(hierarchy.record_parent_ids, dtype=np.int64)
        )
    }
    if len(records) != np.asarray(hierarchy.record_parent_ids).size:
        raise ValueError("Bisection hierarchy repeats an exact parent record.")
    record_parent_vertices = np.asarray(hierarchy.record_parent_vertices, dtype=np.int64)
    record_parent_tags = np.asarray(hierarchy.record_parent_tags, dtype=np.int64)
    record_children = np.asarray(hierarchy.record_child_ids, dtype=np.int64)
    record_midpoints = np.asarray(hierarchy.record_vertex_ids, dtype=np.int64)
    if (
        record_parent_vertices.shape != (len(records), source.topological_dimension + 1)
        or record_parent_tags.shape != (len(records),)
        or record_children.shape != (len(records), 2)
        or record_midpoints.shape != (len(records),)
    ):
        raise ValueError("Bisection hierarchy exact parent/child banks are misaligned.")
    subdivisions = {
        int(parent): row
        for row, parent in enumerate(
            np.asarray(hierarchy.subdivision_parent_ids, dtype=np.int64)
        )
    }
    subdivision_rows = np.sort(
        np.asarray(hierarchy.subdivision_parent_rows, dtype=np.int64), axis=1
    )
    subdivision_children = np.asarray(hierarchy.subdivision_child_ids, dtype=np.int64)
    subdivision_vertices = np.asarray(hierarchy.subdivision_vertex_ids, dtype=np.int64)
    subsets = _SUBDIVISION[source.topological_dimension][0]
    target_cells = {
        int(identifier): (block, row)
        for block in target.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_cells = {
        int(identifier): (block, row)
        for block in source.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    fine_reference: dict[int, tuple[tuple[Fraction, ...], ...]] = {}
    for coarse_id in sorted(set(fine_to_coarse.values())):
        root = target_cells.get(coarse_id)
        record_row = records.get(coarse_id, subdivisions.get(coarse_id))
        if root is None or record_row is None:
            raise ValueError("Coarsening target is not a retained refinement parent.")
        root_block, root_row = root
        if root_block.cell_kind not in ("triangle", "tetrahedron", "simplex:3"):
            raise ValueError("Exact bisection coarsening maps require simplex parents.")
        root_vertices = target_vertex_ids[
            np.asarray(root_block.vertices[root_row], dtype=np.int64)
        ]
        topology = reference_cell_topology(root_block.cell_kind)
        reference_by_vertex = {
            int(vertex): tuple(Fraction(float(value)) for value in reference)
            for vertex, reference in zip(root_vertices, topology.vertices, strict=True)
        }
        parent_queue = [coarse_id]
        visited: set[int] = set()
        while parent_queue:
            parent_id = parent_queue.pop()
            if parent_id in visited:
                continue
            visited.add(parent_id)
            row = records.get(parent_id)
            if row is None:
                row = subdivisions.get(parent_id)
                if row is None:
                    continue
                parent_corners: list[tuple[Fraction, ...]] = []
                for vertex in subdivision_rows[row]:
                    corner = reference_by_vertex.get(int(vertex))
                    if corner is None:
                        raise ValueError(
                            "Subdivision corner lacks exact parent coordinates."
                        )
                    parent_corners.append(corner)
                for subset, created in zip(
                    subsets, subdivision_vertices[row], strict=True
                ):
                    share = Fraction(1, len(subset))
                    created_reference = tuple(
                        share * sum(values, Fraction(0))
                        for values in zip(
                            *(parent_corners[position] for position in subset),
                            strict=True,
                        )
                    )
                    previous = reference_by_vertex.get(int(created))
                    if previous is not None and previous != created_reference:
                        raise ValueError(
                            "Bisection hierarchy assigns one vertex two exact parent "
                            "locations."
                        )
                    reference_by_vertex[int(created)] = created_reference
                parent_queue.extend(int(value) for value in subdivision_children[row])
                continue
            tag = int(record_parent_tags[row])
            vertices = record_parent_vertices[row]
            positions = bisection_label_tables(source.topological_dimension).position
            if not 1 <= tag < positions.size:
                raise ValueError("Bisection parent tag is outside the label tables.")
            first = int(vertices[0])
            second = int(vertices[positions[tag]])
            first_reference = reference_by_vertex.get(first)
            second_reference = reference_by_vertex.get(second)
            if first_reference is None or second_reference is None:
                raise ValueError(
                    "Bisection midpoint endpoint lacks exact parent coordinates."
                )
            midpoint = int(record_midpoints[row])
            midpoint_reference = tuple(
                (left + right) / 2
                for left, right in zip(first_reference, second_reference, strict=True)
            )
            previous = reference_by_vertex.get(midpoint)
            if previous is not None and previous != midpoint_reference:
                raise ValueError(
                    "Bisection hierarchy assigns one vertex two exact parent locations."
                )
            reference_by_vertex[midpoint] = midpoint_reference
            parent_queue.extend(int(value) for value in record_children[row])
        for fine_id, parent_id in fine_to_coarse.items():
            if parent_id != coarse_id:
                continue
            fine = source_cells.get(fine_id)
            if fine is None:
                raise ValueError("Coarsening lineage names an absent active source cell.")
            fine_block, fine_row = fine
            if fine_block.cell_kind != root_block.cell_kind:
                raise ValueError("Bisection coarsening changed its simplex family.")
            corners = source_vertex_ids[
                np.asarray(fine_block.vertices[fine_row], dtype=np.int64)
            ]
            try:
                fine_reference[fine_id] = tuple(
                    reference_by_vertex[int(vertex)] for vertex in corners
                )
            except KeyError as error:
                raise ValueError(
                    "A coarsened fine corner lacks exact hierarchy ancestry."
                ) from error
    fine_ids = np.asarray(sorted(fine_reference), dtype=np.int64)
    coarse_ids = np.asarray(
        [fine_to_coarse[int(value)] for value in fine_ids], dtype=np.int64
    )
    exact = tuple(fine_reference[int(value)] for value in fine_ids)
    execution = np.asarray(
        [[[float(value) for value in point] for point in cell] for cell in exact],
        dtype=np.float64,
    )
    witness = NestedReferenceWitnesses(
        fine_ids,
        coarse_ids,
        execution,
        fine_reference_exact_vertices=exact,
    )
    validate_nested_reference_witnesses(witness, dimension=source.topological_dimension)
    return witness


def _identity_reference_maps_for_transition(
    source: CellMesh, target: CellMesh, /
) -> tuple[ReferenceCellMapWitnesses, ...]:
    """Bind exact same-cell local reference charts across a fixed topology."""
    if source.topology_id != target.topology_id:
        raise ValueError("Identity reference maps require identical cell topology.")
    source_blocks = {block.name: block for block in source.blocks}
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    result = []
    for target_block in target.blocks:
        source_block = source_blocks.get(target_block.name)
        if source_block is None or source_block.cell_kind != target_block.cell_kind:
            raise ValueError(
                "Identity reference maps require matching endpoint cell blocks."
            )
        source_ids = np.asarray(source_block.global_ids, dtype=np.int64)
        target_ids = np.asarray(target_block.global_ids, dtype=np.int64)
        source_corners = source_vertex_ids[
            np.asarray(source_block.vertices, dtype=np.int64)
        ]
        target_corners = target_vertex_ids[
            np.asarray(target_block.vertices, dtype=np.int64)
        ]
        if not np.array_equal(source_ids, target_ids) or not np.array_equal(
            source_corners, target_corners
        ):
            raise ValueError(
                "Identity reference maps require unchanged stable cell-corner identity."
            )
        topology = reference_cell_topology(target_block.cell_kind)
        exact = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in topology.vertices
        )
        exact_bank = tuple(exact for _ in range(target_block.cell_count))
        result.append(
            ReferenceCellMapWitnesses(
                target_ids,
                source_ids,
                target_block.cell_kind,
                source_block.cell_kind,
                np.asarray(
                    [
                        [[float(value) for value in point] for point in cell]
                        for cell in exact_bank
                    ],
                    dtype=np.float64,
                ),
                exact_bank,
            )
        )
    return tuple(result)


class _RootParent(NamedTuple):
    """Root cell of one source cell under a retained root restriction."""

    cell_id: int
    block_name: str | None
    vertex_ids: np.ndarray


class _CoarsenedChart(NamedTuple):
    """Exact restored-parent→root chart of one coarsened target cell."""

    root: ScalarCoordinateElement
    route: np.ndarray
    parent: _RootParent
    root_kind: str
    arguments: tuple[Any, ...]
    exact_points: tuple[tuple[Fraction, ...], ...]


def _fraction_reference_corners(cell_kind: str, /) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(Fraction(float(value)) for value in point)
        for point in reference_cell_topology(cell_kind).vertices
    )


def _source_root_parents(source: CellMeshingResult, /) -> dict[int, _RootParent] | None:
    """Root parent of every source cell when the source map is itself a restriction."""
    restriction = source.geometry.restriction_source
    if restriction is None:
        return None
    parent_ids = restriction.block_parent_cell_ids
    parent_vertices = restriction.block_parent_vertex_ids
    root_blocks = restriction.block_source_blocks
    result: dict[int, _RootParent] = {}
    for block in source.mesh.blocks:
        if block.name not in parent_ids:
            raise ValueError("Source restriction ancestry must name every source block.")
        root_block = None if root_blocks is None else root_blocks[block.name]
        vertices = np.asarray(parent_vertices[block.name], dtype=np.int64)
        for row, (global_id, parent_id) in enumerate(
            zip(
                np.asarray(block.global_ids, dtype=np.int64).tolist(),
                np.asarray(parent_ids[block.name], dtype=np.int64).tolist(),
                strict=True,
            )
        ):
            result[int(global_id)] = _RootParent(
                int(parent_id), root_block, vertices[row][vertices[row] >= 0]
            )
    return result


def _coarsened_root_charts(
    source: CellMeshingResult,
    target: CellMesh,
    coarsening: NestedReferenceWitnesses,
    roots: dict[int, _RootParent] | None,
    /,
) -> dict[int, _CoarsenedChart]:
    """Restore each coarsened parent's exact root chart from its children's charts.

    Every child carries one exact chart into its root cell. Composing it with the
    inverse child→parent bisection map must give one and the same parent chart and
    root cell for all children of a family; otherwise no exact parent map exists.
    """
    if roots is None:
        raise ValueError(
            "Coarsening a non-P1 map needs the retained root restriction of its children."
        )
    elements, routes, _ = source.geometry.resolve(source.mesh)
    fine_to_root: dict[str, ReferenceCellMapWitnesses] = {}
    child_roots: dict[int, tuple[ScalarCoordinateElement, np.ndarray]] = {}
    for block, element, route in zip(source.mesh.blocks, elements, routes, strict=True):
        if not isinstance(element, ScalarCoordinateElement):
            raise ValueError("Source coordinate map has no exact scalar ancestry.")
        corners = _fraction_reference_corners(block.cell_kind)
        route_rows = np.asarray(route, dtype=np.int64)
        charts = []
        exact = []
        root_ids = []
        root_kinds = set()
        interned_charts = {}
        for row, identifier in enumerate(
            np.asarray(block.global_ids, dtype=np.int64).tolist()
        ):
            root, chart = coordinate_reference_chain(element, cell_row=row)
            key = reference_chart_arguments_identity((chart,))
            retained = interned_charts.get(key)
            if retained is None:
                frozen = freeze_reference_chart_arguments((chart,))[0]
                raw_points = tuple(
                    evaluate_reference_chart_arguments(block.cell_kind, frozen, point)
                    for point in corners
                )
                if any(
                    not isinstance(value, Fraction)
                    for point in raw_points
                    for value in point
                ):
                    raise ValueError("Source root-chart corners must be exact rationals.")
                points = tuple(
                    tuple(value for value in point if isinstance(value, Fraction))
                    for point in raw_points
                )
                retained = (frozen, points)
                interned_charts[key] = retained
            charts.append(retained[0])
            exact.append(retained[1])
            root_ids.append(roots[int(identifier)].cell_id)
            root_kinds.add(root.cell_kind)
            child_roots[int(identifier)] = (root, route_rows[row])
        if len(root_kinds) != 1:
            raise ValueError("One source block cannot mix root reference-cell kinds.")
        exact_bank = tuple(exact)
        fine_to_root[block.name] = ReferenceCellMapWitnesses(
            np.arange(block.cell_count, dtype=np.int64),
            np.asarray(root_ids, dtype=np.int64),
            block.cell_kind,
            next(iter(root_kinds)),
            np.asarray(
                [
                    [[float(value) for value in point] for point in cell]
                    for cell in exact_bank
                ],
                dtype=np.float64,
            ),
            exact_bank,
            tuple(charts),
        )
    coarsened = coarsen_reference_cell_maps(coarsening, fine_to_root, source.mesh, target)
    children: dict[int, list[int]] = {}
    for fine_id, coarse_id in zip(
        np.asarray(coarsening.fine_cell_ids, dtype=np.int64).tolist(),
        np.asarray(coarsening.coarse_cell_ids, dtype=np.int64).tolist(),
        strict=True,
    ):
        children.setdefault(int(coarse_id), []).append(int(fine_id))
    result: dict[int, _CoarsenedChart] = {}
    for block in target.blocks:
        witness = coarsened.get(block.name)
        if witness is None:
            continue
        arguments = witness.source_reference_chart_arguments
        if arguments is None:
            raise ValueError("Coarsened root charts must retain exact chart arguments.")
        exact_bank = exact_reference_cell_vertices(witness)
        identifiers = np.asarray(block.global_ids, dtype=np.int64)
        for row, (local, root_id) in enumerate(
            zip(
                np.asarray(witness.target_cell_ids, dtype=np.int64).tolist(),
                np.asarray(witness.source_cell_ids, dtype=np.int64).tolist(),
                strict=True,
            )
        ):
            parent_id = int(identifiers[int(local)])
            family = children[parent_id]
            root, route = child_roots[family[0]]
            if any(
                child_roots[child][0].element_id != root.element_id
                or not np.array_equal(child_roots[child][1], route)
                for child in family[1:]
            ):
                raise ValueError(
                    f"Coarsened cell {parent_id} children bind different root coordinate dofs."
                )
            parent = roots[family[0]]
            if parent.cell_id != int(root_id):
                raise ValueError(
                    "Coarsened root chart disagrees with child root ancestry."
                )
            result[parent_id] = _CoarsenedChart(
                root,
                route,
                parent,
                witness.source_cell_kind,
                tuple(arguments[row]),
                exact_bank[row],
            )
    return result


def _coarsened_corner_coordinates(
    source: CellMeshingResult,
    target: CellMesh,
    coarse: dict[int, _CoarsenedChart],
    coarsening: NestedReferenceWitnesses,
    /,
) -> dict[int, tuple[tuple[Any, ...], ...]]:
    """Exact physical corners of restored parents, read at their children's corners."""
    parents = set(coarse)
    child_ids = [
        int(fine_id)
        for fine_id, coarse_id in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64).tolist(),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64).tolist(),
            strict=True,
        )
        if int(coarse_id) in parents
    ]
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    needed: set[int] = set()
    for block in target.blocks:
        for identifier, vertices in zip(
            np.asarray(block.global_ids, dtype=np.int64),
            np.asarray(block.vertices, dtype=np.int64),
            strict=True,
        ):
            if int(identifier) in parents:
                needed.update(int(value) for value in target_vertex_ids[vertices])
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    selected = set(child_ids)
    requests: list[int] = []
    request_points = []
    request_vertices = []
    for block in source.mesh.blocks:
        corners = _fraction_reference_corners(block.cell_kind)
        for identifier, vertices in zip(
            np.asarray(block.global_ids, dtype=np.int64),
            np.asarray(block.vertices, dtype=np.int64),
            strict=True,
        ):
            if int(identifier) not in selected:
                continue
            points = []
            vertex_ids = []
            for vertex, point in zip(source_vertex_ids[vertices], corners, strict=True):
                vertex_id = int(vertex)
                if vertex_id in needed:
                    needed.remove(vertex_id)
                    points.append(point)
                    vertex_ids.append(vertex_id)
            if points:
                requests.append(int(identifier))
                request_points.append(tuple(points))
                request_vertices.append(vertex_ids)
    if needed:
        raise ValueError("A restored parent corner is not a corner of its children.")
    images = source.geometry.evaluate_exact(
        source.mesh, np.asarray(requests, dtype=np.int64), tuple(request_points)
    )
    vertex_coordinates: dict[int, tuple[Any, ...]] = {}
    for vertices, corners in zip(request_vertices, images, strict=True):
        for vertex_id, coordinate in zip(vertices, corners, strict=True):
            vertex_coordinates[vertex_id] = tuple(coordinate)
    result: dict[int, tuple[tuple[Any, ...], ...]] = {}
    for block in target.blocks:
        vertices = np.asarray(block.vertices, dtype=np.int64)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64)):
            if int(identifier) not in parents:
                continue
            corner_ids = target_vertex_ids[vertices[row]].tolist()
            if any(int(vertex_id) not in vertex_coordinates for vertex_id in corner_ids):
                raise ValueError(
                    "A restored parent corner is not a corner of its children."
                )
            result[int(identifier)] = tuple(
                vertex_coordinates[int(vertex_id)] for vertex_id in corner_ids
            )
    return result


def _quotient_chart_bank(
    source: CellMeshingResult,
    target: CellMesh,
    exact_rows: tuple[tuple[Any, ...], ...] | None,
    /,
) -> ExactPlcCellGeometrySource | None:
    """Exact vertex bank of a periodic P1 target whose vertices are not binary64.

    Every exact row is a quotient-chart point (exact root position translated
    exactly by its winding); the target carries the canonical roundings. Without
    such a row the binary64 carrier is itself exact and needs no bank.
    """
    if exact_rows is None or all(
        Fraction(float(value)) == value for row in exact_rows for value in row
    ):
        return None
    vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    return ExactPlcCellGeometrySource(
        "periodic-quotient-chart",
        source.mesh.mesh_id,
        vertex_ids,
        exact_rows,
        vertex_source_entity_ids=(None,) * vertex_ids.size,
        vertex_occurrence_paths=((),) * vertex_ids.size,
    )


def _vertex_source_target_geometry(
    target: CellMesh, bank: ExactPlcCellGeometrySource | None, /
) -> CellGeometrySpec:
    """Publish a P1 target with its exact vertex bank and rounded carrier."""
    affine = CellGeometrySpec.affine(target)
    if bank is None:
        return affine
    return CellGeometrySpec(
        dict(zip(affine.block_names, affine.elements, strict=True)),
        {
            name: np.asarray(route)
            for name, route in zip(affine.block_names, affine.geometry_dofs, strict=True)
        },
        target.coordinates,
        source_map=bank,
        source_mesh=target,
    )


def _metric_exact_source_vertices(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[Fraction, ...], ...]:
    """Read the rational physical vertex bank from the accepted coordinate map."""
    if (
        geometry.exact_coordinate_bank is not None
        and geometry.coordinates.shape[0] == mesh.vertex_global_ids.size
        and mesh.blocks
        and all(block.cell_kind == mesh.blocks[0].cell_kind for block in mesh.blocks)
        and mesh.blocks[0].cell_kind in ("tetrahedron", "triangle")
    ):
        # A vertex-indexed nodal map reads its exact coefficient at each
        # reference corner. An authored bank also rules out chart lifting.
        elements, routes, _ = geometry.resolve(mesh)
        nodal = lagrange_element(mesh.blocks[0].cell_kind, 1)
        if all(
            element is nodal
            and np.array_equal(np.asarray(route), np.asarray(block.vertices))
            for block, element, route in zip(mesh.blocks, elements, routes, strict=True)
        ):
            covered = np.zeros(mesh.vertex_global_ids.size, dtype=np.bool_)
            for block in mesh.blocks:
                covered[np.asarray(block.vertices)] = True
            if not np.all(covered):
                raise ValueError(
                    "Exact source geometry does not cover every metric vertex."
                )
            rows = tuple(geometry.source_coordinates())
            if all(isinstance(value, Fraction) for point in rows for value in point):
                return tuple(
                    tuple(value for value in point if isinstance(value, Fraction))
                    for point in rows
                )
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    bank: dict[int, tuple[Fraction, ...]] = {}
    for block in mesh.blocks:
        identifiers = np.asarray(block.global_ids, dtype=np.int64)
        corners = _fraction_reference_corners(block.cell_kind)
        values = geometry.evaluate_exact(
            mesh, identifiers, tuple(corners for _ in identifiers)
        )
        for cell, points in zip(np.asarray(block.vertices), values, strict=True):
            for row, point in zip(cell, points, strict=True):
                if any(not isinstance(value, Fraction) for value in point):
                    raise ValueError(
                        "Local metric ancestry requires rational source vertices."
                    )
                exact = tuple(value for value in point if isinstance(value, Fraction))
                identifier = int(vertex_ids[int(row)])
                previous = bank.setdefault(identifier, exact)
                if previous != exact:
                    raise ValueError(
                        "Exact source maps disagree at a shared metric vertex."
                    )
    if len(bank) != vertex_ids.size:
        raise ValueError("Exact source geometry does not cover every metric vertex.")
    return tuple(bank[int(identifier)] for identifier in vertex_ids)


def _affine_edit_geometry(
    source: CellMeshingResult,
    target: CellMesh,
    edit: CellTopologyEdit,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None,
    /,
) -> CellGeometrySpec:
    """Preserve authored exact stencil images when the carrier must round them."""
    if exact_source_vertices is None:
        return CellGeometrySpec.affine(target)
    source_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    source_points = dict(zip(source_ids.tolist(), exact_source_vertices, strict=True))
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    exact_targets: dict[int, tuple[Fraction, ...]] = {}
    for identifier, terms in zip(
        np.asarray(edit.vertex_global_ids, dtype=np.int64).tolist(),
        _exact_stencil_rows(edit),
        strict=True,
    ):
        if len(terms) == 1:
            vertex, weight = terms[0]
            if weight != 1:
                raise ValueError("Exact metric source stencils must preserve constants.")
            if vertex not in source_points:
                raise ValueError(
                    "Exact metric source stencils must lie in their source cells."
                )
            exact_targets[identifier] = source_points[vertex]
            continue
        if not terms or sum((weight for _, weight in terms), Fraction(0)) != 1:
            raise ValueError("Exact metric source stencils must preserve constants.")
        if any(weight < 0 or vertex not in source_points for vertex, weight in terms):
            raise ValueError(
                "Exact metric source stencils must lie in their source cells."
            )
        exact_targets[identifier] = tuple(
            sum(
                (weight * source_points[vertex][axis] for vertex, weight in terms),
                Fraction(0),
            )
            for axis in range(target.ambient_dimension)
        )
    exact = tuple(exact_targets[int(identifier)] for identifier in target_ids)
    rounded = np.asarray([[float(value) for value in point] for point in exact])
    if not np.array_equal(rounded, np.asarray(target.coordinates)):
        raise ValueError(
            "Metric target coordinates are not canonical exact-stencil roundings."
        )
    if all(Fraction(float(value)) == value for point in exact for value in point):
        return CellGeometrySpec.affine(target)
    bank = ExactPlcCellGeometrySource(
        source.mesh.mesh_id,
        cell_geometry_id(source.geometry),
        target_ids,
        exact,
        vertex_source_entity_ids=(None,) * len(exact),
        vertex_occurrence_paths=((),) * len(exact),
    )
    return _vertex_source_target_geometry(target, bank)


def _retained_periodic_exact_rows(
    source: CellMeshingResult, target: CellMesh, /
) -> tuple[tuple[Any, ...], ...] | None:
    """Exact target rows of a periodic coarsening whose vertices are all retained."""
    from ..discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource

    topology = source.mesh.periodic_topology
    witness = None if topology is None else topology.exact_coordinate_source
    # Power witnesses address exact rows by source sites, not retained vertex IDs.
    if not isinstance(
        witness, (ExactPlcCellGeometrySource, ExactPeriodicAlgebraicSource)
    ):
        return None
    exact_by_id = dict(
        zip(
            np.asarray(witness.vertex_global_ids, dtype=np.int64).tolist(),
            witness.source_coordinates(),
            strict=True,
        )
    )
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64).tolist()
    if any(identifier not in exact_by_id for identifier in target_ids):
        raise ValueError("Periodic coarsening must retain exact source vertices only.")
    rows = tuple(tuple(exact_by_id[identifier]) for identifier in target_ids)
    if not np.array_equal(
        np.asarray([[float(value) for value in row] for row in rows], dtype=np.float64),
        np.asarray(target.coordinates, dtype=np.float64),
    ):
        raise ValueError("Periodic coarsening target differs from its exact source rows.")
    return rows


def _only_nonnested_replacements(
    source: CellMesh, target: CellMesh, edit: CellTopologyEdit, /
) -> bool:
    """Neither a recorded parent chart nor an implicit identity chart can exist."""
    if edit.refinement is not None or edit.coarsening is not None:
        return False
    cells = edit.relations[-1]
    if cells.dimension != source.topological_dimension or not cells.kinds.size:
        return False
    if not np.all(cells.kinds == int(EntityLineageKind.SWAPPED_FROM)):
        return False
    # Only use the cheap disjoint-range proof. Overlapping ID ranges keep
    # the normal exact identity-key check, not a guessed family association.
    last_source = max(
        np.max(np.asarray(block.global_ids), initial=-1) for block in source.blocks
    )
    return all(
        np.all(np.asarray(block.global_ids) > last_source) for block in target.blocks
    )


def _restricted_target_geometry(
    source: CellMeshingResult,
    target: CellMesh,
    edit: CellTopologyEdit,
    /,
    *,
    coarsening: NestedReferenceWitnesses | None = None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None = None,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[ReferenceCellMapWitnesses, ...],
    tuple[tuple[Any, ...], ...] | None,
]:
    """Restrict an exact source coordinate map through target→source cell maps.

    The last item is the exact target vertex bank (target vertex order) of a
    periodic P1 source, whose target is published on its lifted vertex-indexed
    carrier once the caller binds the quotient; it is ``None`` otherwise.
    """
    if (
        coarsening is None
        and source.mesh.topology_id == target.topology_id
        and _piecewise_linear_geometry(source.mesh, source.geometry)
    ):
        target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
        edit_vertex_ids = np.asarray(edit.vertex_global_ids, dtype=np.int64)
        stencil_valid = np.asarray(edit.stencil_valid, dtype=np.bool_)
        if (
            edit_vertex_ids.shape != target_vertex_ids.shape
            or not np.array_equal(np.sort(edit_vertex_ids), np.sort(target_vertex_ids))
            or stencil_valid.ndim != 2
            or stencil_valid.shape[0] != edit_vertex_ids.size
        ):
            raise ValueError(
                "Fixed-topology vertex ancestry does not cover the target vertices."
            )
        stencil_rows = {
            int(identifier): row for row, identifier in enumerate(edit_vertex_ids)
        }
        if any(
            not np.any(stencil_valid[stencil_rows[int(identifier)]])
            for identifier in target_vertex_ids
        ):
            return (
                target,
                _affine_edit_geometry(source, target, edit, exact_source_vertices),
                (),
                None,
            )
        reference_maps = _identity_reference_maps_for_transition(source.mesh, target)
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            reference_maps,
            None,
        )
    if (
        coarsening is None
        and source.mesh.periodic_topology is None
        and _only_nonnested_replacements(source.mesh, target, edit)
        and _piecewise_linear_geometry(source.mesh, source.geometry)
    ):
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            (),
            None,
        )
    try:
        reference_maps = reference_cell_maps_from_edit(source.mesh, target, edit)
    except ValueError:
        try:
            reference_maps = _available_reference_maps(source.mesh, target, edit)
        except ValueError:
            if _piecewise_linear_geometry(source.mesh, source.geometry):
                return (
                    target,
                    _affine_edit_geometry(source, target, edit, exact_source_vertices),
                    (),
                    None,
                )
            raise ValueError(
                "A non-P1 source map needs exact reference ancestry for every target cell."
            ) from None
        if (
            not _piecewise_linear_geometry(source.mesh, source.geometry)
            and coarsening is None
        ):
            raise ValueError(
                "A non-P1 source map needs exact reference ancestry for every target cell."
            ) from None
    if coarsening is not None and _piecewise_linear_geometry(
        source.mesh, source.geometry
    ):
        # A restored P1 parent is affine on its own exact corners; its children are
        # distinct roots, so no single root chart exists or is needed. A periodic
        # target retains source vertices only, so its exact rows are the source
        # witness rows that the periodic quotient bank must carry forward.
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            reference_maps,
            _retained_periodic_exact_rows(source, target),
        )
    roots = _source_root_parents(source)
    coarse = (
        {}
        if coarsening is None
        else _coarsened_root_charts(source, target, coarsening, roots)
    )
    coarse_corners = (
        {}
        if coarsening is None or not coarse
        else _coarsened_corner_coordinates(source, target, coarse, coarsening)
    )
    # Both map producers above validate every witness against its exact bank.
    records = _reference_map_rows(reference_maps, validated=True)
    if set(records) & set(coarse):
        raise ValueError("Reference maps assign one target cell more than once.")
    target_ids = {
        int(identifier)
        for block in target.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    if set(records) | set(coarse) != target_ids:
        if _piecewise_linear_geometry(source.mesh, source.geometry):
            return (
                target,
                _affine_edit_geometry(source, target, edit, exact_source_vertices),
                reference_maps,
                None,
            )
        raise ValueError("A non-P1 source map needs an exact map for every target cell.")
    source_cell_rows = {
        int(identifier): (block_index, row)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_elements, source_routes, _ = source.geometry.resolve(source.mesh)
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    # Host vertex and route tables per source block, read per target row below.
    source_cells = tuple(
        np.asarray(block.vertices, dtype=np.int64) for block in source.mesh.blocks
    )
    source_route_tables = tuple(np.asarray(route) for route in source_routes)
    witness_source_ids = {
        id(witness): np.asarray(witness.source_cell_ids, dtype=np.int64).tolist()
        for witness in reference_maps
    }
    # Root element and local-to-root chart of each source cell, formed once per
    # source cell; ``True`` marks an identity chart, whose composition with a
    # polynomial target chart is that chart itself.
    source_chains: dict[int, tuple[ScalarCoordinateElement, tuple[Any, ...], bool]] = {}
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    target_elements: dict[str, Any] = {}
    target_routes: dict[str, np.ndarray] = {}
    target_parents: dict[str, np.ndarray] = {}
    target_parent_vertices: dict[str, np.ndarray] = {}
    target_parent_maps: dict[str, ReferenceCellMapWitnesses] = {}
    target_source_blocks: dict[str, str | None] = {}
    exact_vertex_coordinates: dict[int, tuple[Any, ...]] = {}
    for target_block in target.blocks:
        identifiers = np.asarray(target_block.global_ids, dtype=np.int64)
        target_cells = np.asarray(target_block.vertices, dtype=np.int64)
        target_cell_vertices = target_vertex_ids[target_cells].tolist()
        target_corners = _fraction_reference_corners(target_block.cell_kind)
        chart_basis = _reference_chart_basis(target_block.cell_kind)
        block_roots: list[ScalarCoordinateElement] = []
        charts: list[tuple[ExpressionInput, ...]] = []
        parent_ids: list[int] = []
        parent_vertices: list[np.ndarray] = []
        parent_blocks: list[str | None] = []
        routes = []
        exact_cells = []
        parent_kinds = set()
        reference_charts: dict[
            tuple[tuple[Fraction, ...], ...], tuple[ExpressionInput, ...]
        ] = {}
        # Exact source images of target corners, evaluated for the whole block
        # at once: each evaluation resolves the source map over every cell. A
        # corner shared by children of one parent at one exact point is
        # evaluated once.
        corner_images: dict[int, tuple[tuple[Any, ...], ...]] = {}
        pending_rows: list[tuple[int, list[int]]] = []
        pending_sources: list[int] = []
        pending_points: list[tuple[tuple[Fraction, ...], ...]] = []
        pending_keys: dict[tuple[int, int], tuple[int, tuple[Fraction, ...]]] = {}
        for row, target_id in enumerate(identifiers.tolist()):
            restored = coarse.get(int(target_id))
            if restored is not None:
                block_roots.append(restored.root)
                charts.append(restored.arguments)
                routes.append(restored.route)
                parent_ids.append(restored.parent.cell_id)
                parent_vertices.append(restored.parent.vertex_ids)
                parent_blocks.append(restored.parent.block_name)
                parent_kinds.add(restored.root_kind)
                exact_cells.append(restored.exact_points)
                corner_images[row] = coarse_corners[int(target_id)]
            else:
                witness, map_row, exact_points = records[int(target_id)]
                source_id = witness_source_ids[id(witness)][map_row]
                owner = source_cell_rows.get(source_id)
                if owner is None:
                    raise ValueError("A reference map names an absent source cell.")
                source_block_index, source_row = owner
                source_block = source.mesh.blocks[source_block_index]
                chain = source_chains.get(source_id)
                if chain is None:
                    source_element = source_elements[source_block_index]
                    if not isinstance(source_element, ScalarCoordinateElement):
                        raise ValueError(
                            "Source coordinate map has no exact scalar ancestry."
                        )
                    chain_root, chain_arguments = coordinate_reference_chain(
                        source_element, cell_row=source_row
                    )
                    chain = (
                        chain_root,
                        chain_arguments,
                        chain_arguments == axes(len(chain_arguments)),
                    )
                    source_chains[source_id] = chain
                root, source_chart, identity_chart = chain
                chart = reference_charts.get(exact_points)
                if chart is None:
                    chart = _reference_chart_from_basis(chart_basis, exact_points)
                    reference_charts[exact_points] = chart
                composed = (
                    chart
                    if identity_chart and all(type(value) is dict for value in chart)
                    else tuple(compose_expression(value, chart) for value in source_chart)
                )
                block_roots.append(root)
                charts.append(composed)
                routes.append(source_route_tables[source_block_index][source_row])
                if roots is None:
                    # The source is the root: ancestry is the target→source map itself.
                    parent_ids.append(source_id)
                    parent_vertices.append(
                        source_vertex_ids[source_cells[source_block_index][source_row]]
                    )
                    parent_blocks.append(source_block.name)
                    parent_kinds.add(witness.source_cell_kind)
                    exact_cells.append(exact_points)
                else:
                    # A restricted source composes its root chart, so ancestry stays
                    # bound to the retained root instead of the intermediate mesh.
                    parent = roots[source_id]
                    parent_ids.append(parent.cell_id)
                    parent_vertices.append(parent.vertex_ids)
                    parent_blocks.append(parent.block_name)
                    parent_kinds.add(root.cell_kind)
                    root_points = tuple(
                        evaluate_reference_chart_arguments(
                            target_block.cell_kind, composed, point
                        )
                        for point in target_corners
                    )
                    if any(
                        not isinstance(value, Fraction)
                        for point in root_points
                        for value in point
                    ):
                        raise ValueError(
                            "Composed root-chart corners must be exact rationals."
                        )
                    exact_cells.append(
                        tuple(
                            tuple(value for value in point if isinstance(value, Fraction))
                            for point in root_points
                        )
                    )
                slots = []
                for vertex_id, point in zip(
                    target_cell_vertices[row], exact_points, strict=True
                ):
                    known = pending_keys.get((source_id, vertex_id))
                    if known is not None and known[1] == point:
                        slots.append(known[0])
                        continue
                    slots.append(len(pending_points))
                    pending_keys[source_id, vertex_id] = (len(pending_points), point)
                    pending_sources.append(source_id)
                    pending_points.append((point,))
                pending_rows.append((row, slots))
        if pending_rows:
            images = source.geometry.evaluate_exact(
                source.mesh,
                np.asarray(pending_sources, dtype=np.int64),
                tuple(pending_points),
            )
            corner_images.update(
                (row, tuple(images[slot][0] for slot in slots))
                for row, slots in pending_rows
            )
            del images
        del pending_rows, pending_sources, pending_points, pending_keys
        for row in range(identifiers.size):
            for vertex_id, coordinate in zip(
                target_cell_vertices[row],
                corner_images[row],
                strict=True,
            ):
                previous = exact_vertex_coordinates.get(int(vertex_id))
                if previous is not None and previous != tuple(coordinate):
                    raise ValueError(
                        "Adjacent exact source restrictions disagree at a shared target vertex."
                    )
                exact_vertex_coordinates[int(vertex_id)] = tuple(coordinate)
        del corner_images, target_cell_vertices
        if len({root.element_id for root in block_roots}) != 1:
            raise ValueError(
                "One target block cannot mix unrelated source coordinate roots."
            )
        if len(parent_kinds) != 1:
            raise ValueError("One target block cannot mix source reference-cell kinds.")
        root = block_roots[0]
        route_array = np.asarray(routes, dtype=np.int32)
        if route_array.shape[1] != root.local_dof_count:
            raise ValueError(
                "Exact source restriction changed the coordinate basis width."
            )
        target_elements[target_block.name] = PerCellRestrictedCellGeometryElement(
            root,
            target_block.cell_kind,
            identifiers,
            parent_ids,
            tuple(charts),
        )
        target_routes[target_block.name] = route_array
        target_parents[target_block.name] = np.asarray(parent_ids, dtype=np.int64)
        parent_width = max(len(value) for value in parent_vertices)
        padded = np.full((len(parent_vertices), parent_width), -1, dtype=np.int64)
        for row, values in enumerate(parent_vertices):
            padded[row, : len(values)] = values
        target_parent_vertices[target_block.name] = padded
        target_source_blocks[target_block.name] = parent_blocks[0]
        exact_values = tuple(exact_cells)
        target_parent_maps[target_block.name] = ReferenceCellMapWitnesses(
            np.arange(identifiers.size, dtype=np.int64),
            np.asarray(parent_ids, dtype=np.int64),
            target_block.cell_kind,
            next(iter(parent_kinds)),
            np.fromiter(
                (
                    float(value)
                    for cell in exact_values
                    for point in cell
                    for value in point
                ),
                dtype=np.float64,
                count=len(exact_values) * len(exact_values[0]) * len(exact_values[0][0]),
            ).reshape(len(exact_values), len(exact_values[0]), len(exact_values[0][0])),
            exact_values,
            None if roots is None else freeze_reference_chart_arguments(charts),
        )
    if set(exact_vertex_coordinates) != set(int(value) for value in target_vertex_ids):
        raise ValueError("Exact target maps do not cover every target coordinate vertex.")
    target_coordinates = np.asarray(
        [
            [float(value) for value in exact_vertex_coordinates[int(identifier)]]
            for identifier in target_vertex_ids
        ],
        dtype=np.float64,
    )
    if not np.array_equal(target_coordinates, np.asarray(target.coordinates)):
        target = CellMesh(
            target_coordinates,
            target.blocks,
            vertex_global_ids=target.vertex_global_ids,
            entity_global_ids={
                dimension: np.asarray(
                    target.entity_set(dimension).entity_ids, dtype=np.int64
                )
                for dimension in range(target.topological_dimension + 1)
            },
            numeric_version=target.numeric_version,
            periodic_topology=target.periodic_topology,
        )
    if source.mesh.periodic_topology is not None and _piecewise_linear_geometry(
        source.mesh, source.geometry
    ):
        exact_rows = tuple(
            exact_vertex_coordinates[int(identifier)] for identifier in target_vertex_ids
        )
        return target, CellGeometrySpec.affine(target), reference_maps, exact_rows
    named_source_blocks = (
        None
        if any(name is None for name in target_source_blocks.values())
        else {name: str(value) for name, value in target_source_blocks.items()}
    )
    ancestry = source.geometry.restriction_source
    if ancestry is None:
        restriction = CellGeometryRestrictionSource(
            cell_geometry_id(source.geometry),
            source.mesh.topology_id,
            target_parents,
            target_parent_vertices,
            block_source_blocks=named_source_blocks,
            block_parent_reference_maps=target_parent_maps,
        )
    else:
        restriction = CellGeometryRestrictionSource(
            ancestry.source_geometry_id,
            ancestry.source_topology_id,
            target_parents,
            target_parent_vertices,
            block_source_blocks=named_source_blocks,
            carrier_publication=ancestry.carrier_publication,
            block_parent_reference_maps=target_parent_maps,
            carrier_geometry=ancestry.carrier_geometry,
        )
    # The target routes index the source coordinate rows, so an exact source bank
    # (e.g. a curved map's exact edge midpoints) restricts row for row.
    bank = source.geometry.exact_coordinate_bank
    source_map = None
    if bank is not None:
        from ._curving import _exact_coordinate_bank_source_map

        source_map = _exact_coordinate_bank_source_map(
            target,
            target.mesh_id,
            target.numeric_version,
            ("adaptation-restriction", str(source.geometry.source_map_id)),
            bank,
            np.asarray(source.geometry.coordinates, dtype=np.float64),
        )
    geometry = CellGeometrySpec(
        target_elements,
        target_routes,
        source.geometry.coordinates,
        source_map=source_map,
        source_mesh=None if source_map is None else target,
        restriction_source=restriction,
    )
    return target, geometry, reference_maps, None


def _transition_geometry_record(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    refinement: Any = None,
    coarsening: Any = None,
    coarsening_partition: ReferenceCellPartition | None = None,
) -> CellGeometryTransition:
    """Bind only coordinate-map equality witnesses, not relocation charts."""
    retained_maps = reference_maps
    if (
        retained_maps
        and refinement is None
        and coarsening is None
        and coarsening_partition is None
        and source.mesh.topology_id == target.topology_id
        and _piecewise_linear_geometry(source.mesh, source.geometry)
        and _piecewise_linear_geometry(target, geometry)
        and not np.array_equal(
            np.asarray(source.mesh.coordinates, dtype=np.float64),
            np.asarray(target.coordinates, dtype=np.float64),
        )
    ):
        retained_maps = ()
    return CellGeometryTransition(
        source.mesh,
        source.geometry,
        target,
        geometry,
        evidence=CellGeometryTransitionEvidence(
            "nested_restriction"
            if retained_maps or refinement or coarsening or coarsening_partition
            else "vertex_displacement",
            reference_map_count=sum(
                np.asarray(value.target_cell_ids).size for value in retained_maps
            ),
            refinement_map_count=0
            if refinement is None
            else len(refinement.fine_cell_ids),
            coarsening_map_count=(
                (0 if coarsening is None else len(coarsening.fine_cell_ids))
                + (
                    0
                    if coarsening_partition is None
                    else sum(
                        len(group.target_cell_ids) for group in coarsening_partition.maps
                    )
                )
            ),
        ),
        reference_map=retained_maps or None,
        refinement=refinement,
        coarsening=coarsening,
        coarsening_partition=coarsening_partition,
    )


def _retarget_surface_chart_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SurfaceChartWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None = None,
) -> SurfaceChartWitness:
    """Compose exact source material charts through cell lineage/reference maps."""
    if any(
        block.cell_kind != "triangle" for block in (*source.mesh.blocks, *target.blocks)
    ):
        raise ValueError(
            "Surface chart transitions require triangular source and target cells."
        )
    source_rows = {
        int(identifier): (block_index, row)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    witness_rows = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(witness.cell_global_ids, dtype=np.int64)
        )
    }
    maps = _reference_map_rows(reference_maps)
    source_patches = np.asarray(witness.patches, dtype=np.int64)
    source_roots = np.asarray(witness.source_root_cell_ids, dtype=np.int64)
    relation = lineage.entity_lineage(target.topological_dimension)
    coarsened: dict[int, list[int]] = {}
    for source_id, target_id, kind in zip(
        np.asarray(relation.source_global_ids, dtype=np.int64),
        np.asarray(relation.target_global_ids, dtype=np.int64),
        np.asarray(relation.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        if int(kind) == int(EntityLineageKind.COARSENED_INTO):
            coarsened.setdefault(int(target_id), []).append(int(source_id))
    exact_coarsening: dict[int, tuple[int, tuple[tuple[Fraction, ...], ...]]] = {}
    if coarsening is not None:
        validate_nested_reference_witnesses(
            coarsening, dimension=target.topological_dimension
        )
        for fine_id, coarse_id, exact_points in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64),
            exact_reference_vertices(coarsening),
            strict=True,
        ):
            fine, coarse = int(fine_id), int(coarse_id)
            if fine in exact_coarsening:
                raise ValueError("Exact chart coarsening repeats a source cell.")
            exact_coarsening[fine] = (coarse, exact_points)
    preserved_cells = {
        int(target_id)
        for source_id, target_id, kind in zip(
            np.asarray(relation.source_global_ids, dtype=np.int64),
            np.asarray(relation.target_global_ids, dtype=np.int64),
            np.asarray(relation.relation_kinds, dtype=np.int32),
            strict=True,
        )
        if int(kind)
        in (int(EntityLineageKind.PRESERVED), int(EntityLineageKind.RELOCATED))
    }

    target_ids: list[int] = []
    patches: list[int] = []
    charts: list[tuple[tuple[Fraction, ...], ...]] = []
    roots: list[int] = []
    root_mesh_bindings: list[SurfaceRootMeshCellBinding | None] = []
    pieces: list[tuple[int, ...]] = []
    entities: list[str] = []
    occurrences: list[tuple[str, ...]] = []
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    # One fingerprint of the whole target geometry binds every cell.
    geometry_id = cell_geometry_id(geometry)
    for block in target.blocks:
        cell_vertices = np.asarray(block.vertices, dtype=np.int64)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64)):
            cell_id = int(identifier)
            map_record = maps.get(cell_id)
            if map_record is not None:
                map_witness, map_row, exact_points = map_record
                source_id = int(
                    np.asarray(map_witness.source_cell_ids, dtype=np.int64)[map_row]
                )
                parent = witness_rows.get(source_id)
                if parent is None or source_id not in source_rows:
                    raise ValueError(
                        "A target surface cell lacks witnessed source chart ancestry."
                    )
                source_block_index, source_row = source_rows[source_id]
                source_kind = source.mesh.blocks[source_block_index].cell_kind
                basis = coordinate_source_basis(lagrange_element(source_kind, 1))
                source_chart = _exact_chart_from_tokens(
                    witness.chart_rational_tokens, parent
                )
                chart_expressions = linear_combinations(
                    basis,
                    tuple(
                        tuple(point[axis] for point in source_chart) for axis in range(2)
                    ),
                )
                corner_values = tuple(
                    tuple(
                        evaluate_expression(value, point) for value in chart_expressions
                    )
                    for point in exact_points
                )
                chart = tuple(
                    tuple(value for value in point if isinstance(value, Fraction))
                    for point in corner_values
                )
                if chart != corner_values:
                    raise ValueError(
                        "A refined surface chart left the rational source chart."
                    )
                patch = int(source_patches[parent])
                root = int(source_roots[parent])
                root_mesh_binding = witness.root_mesh_cell_bindings[parent]
                piece = witness.source_piece_ids[parent]
                entity = witness.geometry_entity_ids[parent]
                occurrence = witness.occurrence_paths[parent]
            elif cell_id in witness_rows and cell_id in preserved_cells:
                parent = witness_rows[cell_id]
                if cell_id not in source_rows:
                    raise ValueError(
                        "Preserved chart cell ID is absent from its source mesh."
                    )
                chart = _exact_chart_from_tokens(witness.chart_rational_tokens, parent)
                patch = int(source_patches[parent])
                root = int(source_roots[parent])
                root_mesh_binding = witness.root_mesh_cell_bindings[parent]
                piece = witness.source_piece_ids[parent]
                entity = witness.geometry_entity_ids[parent]
                occurrence = witness.occurrence_paths[parent]
            else:
                parents = coarsened.get(cell_id, ())
                if not parents:
                    raise ValueError(
                        f"Target surface cell {cell_id} has unknown chart lineage."
                    )
                nested_parents = {
                    fine
                    for fine, (coarse, _) in exact_coarsening.items()
                    if coarse == cell_id
                }
                if len(set(parents)) != len(parents) or set(parents) != nested_parents:
                    raise ValueError(
                        "Coarsened surface chart lacks complete exact reference ancestry."
                    )
                rows = [witness_rows.get(parent) for parent in parents]
                if any(value is None for value in rows):
                    raise ValueError(
                        "A coarsened surface cell lost source chart ancestry."
                    )
                parent_rows = [value for value in rows if value is not None]
                # Root-mesh bindings name each child cell itself; only their
                # presence is family identity, and the parent rebinds below.
                identities = {
                    (
                        int(source_patches[parent]),
                        int(source_roots[parent]),
                        witness.source_piece_ids[parent],
                        witness.geometry_entity_ids[parent],
                        witness.occurrence_paths[parent],
                        witness.root_mesh_cell_bindings[parent] is None,
                    )
                    for parent in parent_rows
                }
                if len(identities) != 1:
                    raise ValueError(
                        "Coarsening crosses distinct source chart pieces or occurrences."
                    )
                patch, root, piece, entity, occurrence, unbound = next(iter(identities))
                root_mesh_binding = (
                    None if unbound else witness.root_mesh_cell_bindings[parent_rows[0]]
                )
                vertex_chart: dict[int, tuple[Fraction, ...]] = {}
                for parent, parent_row in zip(parents, parent_rows, strict=True):
                    source_block_index, source_row = source_rows[parent]
                    source_block = source.mesh.blocks[source_block_index]
                    source_vertices = source_vertex_ids[
                        np.asarray(source_block.vertices[source_row], dtype=np.int64)
                    ]
                    for vertex_id, value in zip(
                        source_vertices.tolist(),
                        _exact_chart_from_tokens(
                            witness.chart_rational_tokens, parent_row
                        ),
                        strict=True,
                    ):
                        previous = vertex_chart.get(int(vertex_id))
                        if previous is not None and previous != value:
                            raise ValueError(
                                "Neighboring source chart cells disagree at a shared vertex."
                            )
                        vertex_chart[int(vertex_id)] = value
                target_vertices = target_vertex_ids[cell_vertices[row]]
                try:
                    chart = tuple(vertex_chart[int(value)] for value in target_vertices)
                except KeyError as error:
                    raise ValueError(
                        "A coarsened chart corner has no exact source vertex ancestry."
                    ) from error
                parent_chart = _reference_chart_expressions(block.cell_kind, chart)
                for parent in parents:
                    _, child_to_parent = exact_coarsening[parent]
                    child_map = _reference_chart_expressions(
                        block.cell_kind, child_to_parent
                    )
                    child_chart = tuple(
                        compose_expression(value, child_map) for value in parent_chart
                    )
                    parent_row = witness_rows[parent]
                    for local_point, observed in zip(
                        reference_cell_topology(block.cell_kind).vertices,
                        _exact_chart_from_tokens(
                            witness.chart_rational_tokens, parent_row
                        ),
                        strict=True,
                    ):
                        exact_local_point = tuple(
                            Fraction(float(value)) for value in local_point
                        )
                        predicted = tuple(
                            evaluate_expression(value, exact_local_point)
                            for value in child_chart
                        )
                        if predicted != observed:
                            raise ValueError(
                                "Coarsened surface chart is not an exact restriction "
                                "of its source children."
                            )
            target_ids.append(cell_id)
            patches.append(patch)
            charts.append(chart)
            roots.append(root)
            # Root-mesh ancestry rebinds to the actual target cell, as for the root.
            root_mesh_bindings.append(
                None
                if root_mesh_binding is None
                else SurfaceRootMeshCellBinding(geometry_id, target.topology_id, cell_id)
            )
            pieces.append(tuple(piece))
            entities.append(entity)
            occurrences.append(tuple(occurrence))
    return SurfaceChartWitness(
        geometry_id=geometry_id,
        topology_id=target.topology_id,
        domain_id=witness.domain_id,
        cell_global_ids=np.asarray(target_ids, dtype=np.int64),
        patches=np.asarray(patches, dtype=np.int32),
        charts=np.asarray(
            [[[float(value) for value in point] for point in chart] for chart in charts],
            dtype=np.float64,
        ),
        chart_rational_tokens=surface_chart_tokens(tuple(charts)),
        source_root_cell_ids=np.asarray(roots, dtype=np.int64),
        source_piece_ids=tuple(pieces),
        geometry_entity_ids=tuple(entities),
        occurrence_paths=tuple(occurrences),
        root_mesh_cell_bindings=tuple(root_mesh_bindings),
    )


def _simplex_chart_weights(
    point: tuple[Fraction, ...],
    vertices: tuple[tuple[Fraction, ...], ...],
    dimension: int,
    /,
) -> tuple[Fraction, ...] | None:
    if len(vertices) != dimension + 1 or any(
        len(value) != len(point) for value in vertices
    ):
        return None
    if dimension not in (1, 2, 3) or (dimension == 3 and len(point) != 3):
        return None
    scale = lcm(*(value.denominator for vertex in (point, *vertices) for value in vertex))
    integer_points = tuple(
        tuple(value.numerator * (scale // value.denominator) for value in vertex)
        for vertex in (point, *vertices)
    )
    target, origin, *rest = integer_points
    directions = tuple(
        tuple(vertex[axis] - origin[axis] for axis in range(len(point)))
        for vertex in rest
    )
    delta = tuple(target[axis] - origin[axis] for axis in range(len(point)))
    if dimension == 1:
        first = directions[0]
        axis = next((index for index, value in enumerate(first) if value), None)
        if axis is None:
            return None
        denominator = first[axis]
        numerators = (delta[axis],)
    elif dimension == 2:
        first, second = directions
        pair = next(
            (
                (left, right)
                for left in range(len(point))
                for right in range(left + 1, len(point))
                if first[left] * second[right] != first[right] * second[left]
            ),
            None,
        )
        if pair is None:
            return None
        left, right = pair
        denominator = first[left] * second[right] - first[right] * second[left]
        numerators = (
            delta[left] * second[right] - delta[right] * second[left],
            first[left] * delta[right] - first[right] * delta[left],
        )
    else:
        first, second, third = directions

        def determinant(
            a: tuple[int, ...], b: tuple[int, ...], c: tuple[int, ...]
        ) -> int:
            return (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                - b[0] * (a[1] * c[2] - a[2] * c[1])
                + c[0] * (a[1] * b[2] - a[2] * b[1])
            )

        denominator = determinant(first, second, third)
        if not denominator:
            return None
        numerators = (
            determinant(delta, second, third),
            determinant(first, delta, third),
            determinant(first, second, delta),
        )
    if any(
        sum(
            numerator * direction[axis]
            for numerator, direction in zip(numerators, directions, strict=True)
        )
        != delta[axis] * denominator
        for axis in range(len(point))
    ):
        return None
    all_numerators = (denominator - sum(numerators), *numerators)
    if any(numerator * denominator < 0 for numerator in all_numerators):
        return None
    return tuple(Fraction(numerator, denominator) for numerator in all_numerators)


def _chart_orientation(parameters: Any, dimension: int, /) -> int:
    values = tuple(
        tuple(
            value if isinstance(value, Fraction) else Fraction(float(value))
            for value in row
        )
        for row in parameters
    )
    scale = lcm(*(value.denominator for row in values for value in row))
    integer_values = tuple(
        tuple(value.numerator * (scale // value.denominator) for value in row)
        for row in values
    )
    if dimension == 1:
        delta = integer_values[1][0] - integer_values[0][0]
    else:
        delta = (integer_values[1][0] - integer_values[0][0]) * (
            integer_values[2][1] - integer_values[0][1]
        ) - (integer_values[1][1] - integer_values[0][1]) * (
            integer_values[2][0] - integer_values[0][0]
        )
    return 1 if delta > 0 else -1 if delta < 0 else 0


def _retarget_polyhedral_chart_by_identity(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    /,
) -> SourceBoundaryChartWitness:
    if (
        source.mesh.topology_id != lineage.source_topology_id
        or target.topology_id != lineage.target_topology_id
    ):
        raise ValueError("Boundary chart transition lineage endpoints are stale.")
    if (
        source.mesh.topological_dimension != 3
        or target.topological_dimension != 3
        or any(block.cell_kind != "polyhedron" for block in source.mesh.blocks)
        or any(block.cell_kind != "polyhedron" for block in target.blocks)
        or witness.chart_dimension != 2
        or witness.reference_dimension != 2
    ):
        raise ValueError(
            "Polyhedral chart identity transfer requires 3D polyhedral endpoints."
        )
    face_vertices = np.asarray(witness.target_face_vertex_global_ids, dtype=np.int64)
    if face_vertices.shape != (len(witness.source_chart_ids), 3):
        raise ValueError(
            "Polyhedral chart transfer requires actual source face-triangle IDs."
        )
    if source.mesh.topology_id != target.topology_id or not np.array_equal(
        np.asarray(source.mesh.vertex_global_ids, dtype=np.int64),
        np.asarray(target.vertex_global_ids, dtype=np.int64),
    ):
        raise ValueError(
            "Polyhedral chart transition lacks exact changed-vertex ancestry."
        )

    def retained_ids(dimension: int) -> set[int]:
        relation = lineage.entity_lineage(dimension)
        return {
            int(target_id)
            for source_id, target_id, kind in zip(
                np.asarray(relation.source_global_ids, dtype=np.int64),
                np.asarray(relation.target_global_ids, dtype=np.int64),
                np.asarray(relation.relation_kinds, dtype=np.int32),
                strict=True,
            )
            if int(source_id) == int(target_id)
            and int(kind)
            in (int(EntityLineageKind.PRESERVED), int(EntityLineageKind.RELOCATED))
        }

    witnessed_cells = set(np.asarray(witness.cell_global_ids, dtype=np.int64).tolist())
    witnessed_faces = set(np.asarray(witness.entity_global_ids, dtype=np.int64).tolist())
    witnessed_vertices = set(face_vertices.reshape((-1,)).tolist())
    if not witnessed_cells <= retained_ids(3):
        raise ValueError("Polyhedral chart owner cells lack exact identity lineage.")
    if not witnessed_faces <= retained_ids(2):
        raise ValueError("Polyhedral chart faces lack exact identity lineage.")
    if not witnessed_vertices <= retained_ids(0):
        raise ValueError("Polyhedral chart vertices lack exact identity lineage.")
    if witness.cad_curve_association is not None:
        witness.cad_curve_association.validate_target(target.entity_set(1))
    return SourceBoundaryChartWitness(
        mesh_id=target.mesh_id,
        geometry_id=cell_geometry_id(geometry),
        topology_id=target.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        chart_dimension=witness.chart_dimension,
        reference_dimension=witness.reference_dimension,
        cell_global_ids=np.asarray(witness.cell_global_ids),
        entity_global_ids=np.asarray(witness.entity_global_ids),
        local_entity_indices=np.asarray(witness.local_entity_indices),
        target_reference_vertices=np.asarray(witness.target_reference_vertices),
        target_reference_rational_tokens=witness.target_reference_rational_tokens,
        target_face_vertex_global_ids=face_vertices,
        source_chart_ids=witness.source_chart_ids,
        source_entity_ids=witness.source_entity_ids,
        occurrence_paths=witness.occurrence_paths,
        source_parameters=np.asarray(witness.source_parameters),
        source_parameter_rational_tokens=witness.source_parameter_rational_tokens,
        orientations=np.asarray(witness.orientations),
        implicit_cell_keys=np.asarray(witness.implicit_cell_keys),
        implicit_root_edge_keys=np.asarray(witness.implicit_root_edge_keys),
        cad_plc=witness.cad_plc,
        cad_curve_association=witness.cad_curve_association,
        cad_root_cell_ids=witness.cad_root_cell_ids,
    )


def _split_refined_chart_triangle(
    source_triangle: tuple[tuple[Fraction, ...], ...],
    target_triangle: tuple[tuple[Fraction, ...], ...],
    old_rows: tuple[int, ...],
    old_reference: tuple[tuple[tuple[Fraction, ...], ...], ...],
    old_parameters: tuple[tuple[tuple[Fraction, ...], ...], ...],
    /,
) -> tuple[
    tuple[int, tuple[tuple[Fraction, ...], ...], tuple[tuple[Fraction, ...], ...]], ...
]:
    """Partition a refined face against its actual exact source-chart pieces."""
    from ..geometry._source_fidelity import _area2, _screened_intersection_areas
    from .providers._native_layer import _clip_exact_triangle, _triangle_chart_map

    dimension = len(source_triangle[0])
    axes = next(
        (
            (first, second)
            for first in range(dimension)
            for second in range(first + 1, dimension)
            if (
                (source_triangle[1][first] - source_triangle[0][first])
                * (source_triangle[2][second] - source_triangle[0][second])
                - (source_triangle[1][second] - source_triangle[0][second])
                * (source_triangle[2][first] - source_triangle[0][first])
            )
        ),
        None,
    )
    if axes is None:
        raise ValueError("A target chart subface has a degenerate exact reference map.")
    first_axis, second_axis = axes

    def project(
        points: tuple[tuple[Fraction, ...], ...], /
    ) -> tuple[tuple[Fraction, Fraction], ...]:
        return tuple((point[first_axis], point[second_axis]) for point in points)

    source_uv = project(source_triangle)
    pieces = []
    triangles = []
    for old_row in old_rows:
        old_points = old_reference[old_row]
        old_uv = project(old_points)
        if not _area2(old_uv):
            continue
        # Projection alone is not a coplanarity proof in a volume cell.
        if _triangle_chart_map(old_uv, source_uv, source_triangle) != old_points:
            continue
        polygon = _clip_exact_triangle(source_uv, old_uv)
        for index in range(1, len(polygon) - 1):
            triangle = (polygon[0], polygon[index], polygon[index + 1])
            if not _area2(triangle):
                continue
            triangles.append(triangle)
            pieces.append(
                (
                    old_row,
                    _triangle_chart_map(triangle, source_uv, target_triangle),
                    _triangle_chart_map(triangle, old_uv, old_parameters[old_row]),
                )
            )
    triangle_bank = tuple(triangles)
    if sum((abs(_area2(triangle)) for triangle in triangle_bank), Fraction(0)) != abs(
        _area2(source_uv)
    ) or any(
        area
        for _, _, area in _screened_intersection_areas(
            triangle_bank, triangle_bank, self_pairs=True
        )
    ):
        raise ValueError(
            "A target chart subface lacks a disjoint exact source-piece cover."
        )
    return tuple(pieces)


def _require_disjoint_chart_occurrences(
    rows: list[tuple[tuple[str, str, tuple[str, ...]], dict[str, Any]]], /
) -> None:
    """Admit distinct source occurrences only on disjoint exact target pieces."""
    from ..geometry._source_fidelity import _area2, _screened_intersection_areas
    from .providers._native_layer import _triangle_chart_map

    first = rows[0][1]
    if any(
        (value["cell_id"], value["local_entity"])
        != (first["cell_id"], first["local_entity"])
        for _, value in rows
    ):
        raise ValueError("Distinct chart occurrences do not share one target cell chart.")
    reference = first["reference"]
    if any(len(value["reference"]) != 3 for _, value in rows):
        raise ValueError("Target source chart pieces must be exact triangles.")
    dimension = len(reference[0])
    axes = next(
        (
            (a, b)
            for a in range(dimension)
            for b in range(a + 1, dimension)
            if (
                (reference[1][a] - reference[0][a]) * (reference[2][b] - reference[0][b])
                - (reference[1][b] - reference[0][b])
                * (reference[2][a] - reference[0][a])
            )
        ),
        None,
    )
    if axes is None:
        raise ValueError("A target source chart piece is exactly degenerate.")
    first_axis, second_axis = axes
    triangles = tuple(
        (
            (value["reference"][0][first_axis], value["reference"][0][second_axis]),
            (value["reference"][1][first_axis], value["reference"][1][second_axis]),
            (value["reference"][2][first_axis], value["reference"][2][second_axis]),
        )
        for _, value in rows
    )
    domain = triangles[0]
    for triangle, (_, value) in zip(triangles, rows, strict=True):
        if (
            not _area2(triangle)
            or _triangle_chart_map(triangle, domain, reference) != value["reference"]
        ):
            raise ValueError("Target source chart pieces do not share one exact plane.")
    if any(
        area and rows[left][0] != rows[right][0]
        for left, right, area in _screened_intersection_areas(
            triangles, triangles, self_pairs=True
        )
    ):
        raise ValueError(
            "Distinct source chart occurrences overlap on the target entity."
        )


def _retarget_source_boundary_chart_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    vertex_stencil: VertexInterpolationStencil | None = None,
) -> SourceBoundaryChartWitness:
    cad_curve_association = witness.cad_curve_association
    if witness.cad_plc is not None:
        if any(
            block.cell_kind == "polyhedron"
            for block in (*source.mesh.blocks, *target.blocks)
        ):
            return _retarget_polyhedral_chart_by_identity(
                source, target, geometry, lineage, witness
            )
        if cad_curve_association is not None:
            cad_curve_association.validate_target(source.mesh.entity_set(1))
            if target.topology_id != witness.topology_id:
                if vertex_stencil is None:
                    raise ValueError(
                        "CAD chart transfer requires exact target edge ancestry replay."
                    )
                cad_curve_association = _curve_edges_with_root_ancestry(
                    source, lineage, target, vertex_stencil, cad_curve_association
                )
            cad_curve_association.validate_target(target.entity_set(1))
    if any(
        block.cell_kind == "polyhedron" for block in (*source.mesh.blocks, *target.blocks)
    ):
        return _retarget_polyhedral_chart_by_identity(
            source, target, geometry, lineage, witness
        )
    chart_dimension = witness.chart_dimension
    top_dimension = target.topological_dimension
    if (
        source.mesh.topology_id != lineage.source_topology_id
        or target.topology_id != lineage.target_topology_id
    ):
        raise ValueError("Boundary chart transition lineage endpoints are stale.")
    maps = _reference_map_rows(reference_maps)
    coarsened_by_target: dict[int, list[int]] = {}
    coarsening_reference: dict[int, tuple[int, tuple[tuple[Fraction, ...], ...]]] = {}
    coarsening_tokens: dict[int, tuple[tuple[tuple[int, int], ...], ...]] = {}
    token_templates: dict[
        tuple[tuple[tuple[int, int], ...], ...],
        tuple[tuple[tuple[int, int], ...], ...],
    ] = {}

    def reference_tokens(
        points: tuple[tuple[Fraction, ...], ...], /
    ) -> tuple[tuple[tuple[int, int], ...], ...]:
        tokens = tuple(
            tuple((value.numerator, value.denominator) for value in point)
            for point in points
        )
        return token_templates.setdefault(tokens, tokens)

    mixed_reference_transforms: dict[
        int,
        tuple[
            tuple[tuple[Fraction, ...], ...],
            tuple[Fraction, ...],
        ],
    ] = {}
    mixed_affine_maps = _mixed_coarsening_reference_transforms(mixed_coarsening_maps)
    if coarsening is not None:
        validate_nested_reference_witnesses(coarsening, dimension=top_dimension)
        for fine_id, coarse_id, exact_vertices in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64),
            exact_reference_vertices(coarsening),
            strict=True,
        ):
            fine, coarse = int(fine_id), int(coarse_id)
            if fine in coarsening_reference:
                raise ValueError("Coarsening ancestry repeats a fine source cell.")
            coarsening_reference[fine] = (coarse, exact_vertices)
            coarsening_tokens[fine] = reference_tokens(exact_vertices)
            coarsened_by_target.setdefault(coarse, []).append(fine)
    for mixed_map in mixed_coarsening_maps:
        child_ids = np.asarray(mixed_map.child_cell_ids, dtype=np.int64)
        if child_ids.size != len(mixed_map.child_reference_vertices):
            raise ValueError("Mixed coarsening charts do not align with child IDs.")
        for child_id_raw, exact_vertices in zip(
            child_ids, mixed_map.child_reference_vertices, strict=True
        ):
            child_id = int(child_id_raw)
            if child_id in coarsening_reference:
                raise ValueError("Coarsening ancestry repeats a fine source cell.")
            coarsening_reference[child_id] = (
                mixed_map.parent_cell_id,
                exact_vertices,
            )
            coarsening_tokens[child_id] = reference_tokens(exact_vertices)
            coarsened_by_target.setdefault(mixed_map.parent_cell_id, []).append(child_id)
            mixed_reference_transforms[child_id] = mixed_affine_maps[
                (mixed_map.parent_cell_id, child_id)
            ]
    source_cells = {
        int(identifier): (block_index, row, block)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    parent_by_target = {}
    relation = lineage.entity_lineage(top_dimension)
    for source_id, target_id, kind in zip(
        np.asarray(relation.source_global_ids, dtype=np.int64),
        np.asarray(relation.target_global_ids, dtype=np.int64),
        np.asarray(relation.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        if int(kind) in (
            int(EntityLineageKind.PRESERVED),
            int(EntityLineageKind.REFINED_FROM),
            int(EntityLineageKind.RELOCATED),
        ):
            parent_by_target[int(target_id)] = int(source_id)
    if coarsening_reference:
        lineage_coarsening_pairs = {
            (int(source_id), int(target_id))
            for source_id, target_id, kind in zip(
                np.asarray(relation.source_global_ids, dtype=np.int64),
                np.asarray(relation.target_global_ids, dtype=np.int64),
                np.asarray(relation.relation_kinds, dtype=np.int32),
                strict=True,
            )
            if int(kind) == int(EntityLineageKind.COARSENED_INTO)
        }
        nested_coarsening_pairs = {
            (fine_id, coarse_id)
            for fine_id, (coarse_id, _) in coarsening_reference.items()
        }
        if not nested_coarsening_pairs <= lineage_coarsening_pairs:
            raise ValueError("Nested chart coarsening maps disagree with cell lineage.")
    target_to_source_entity = {}
    coarsened_source_to_target_entity = {}
    source_cells_by_entity: dict[tuple[int, int], list[int]] = {}
    source_cell_ids = np.asarray(witness.cell_global_ids, dtype=np.int64)
    source_entity_ids = np.asarray(witness.entity_global_ids, dtype=np.int64)
    witnessed_source_entities = set(int(value) for value in source_entity_ids)
    witnessed_source_cells = set(int(value) for value in source_cell_ids)

    old_reference_exact = witness.target_reference_charts()
    old_parameters_exact = witness.source_parameter_charts()
    parameter_points = {point for row in old_parameters_exact for point in row}
    parameter_vertex_ids = {
        point: row for row, point in enumerate(sorted(parameter_points))
    }

    def _source_parameter_vertices(
        parameters: tuple[tuple[Fraction, ...], ...], /
    ) -> tuple[int, ...]:
        result = []
        for exact_parameter in parameters:
            identifier = parameter_vertex_ids.get(exact_parameter)
            if identifier is None:
                identifier = len(parameter_vertex_ids)
                parameter_vertex_ids[exact_parameter] = identifier
            result.append(identifier)
        return tuple(result)

    source_rows_by_cell: dict[int, list[int]] = {}
    for row, (cell_id, entity_id) in enumerate(
        zip(source_cell_ids, source_entity_ids, strict=True)
    ):
        source_cells_by_entity.setdefault((int(cell_id), int(entity_id)), []).append(row)
        source_rows_by_cell.setdefault(int(cell_id), []).append(row)
    coarse_cell_relation = np.asarray(relation.relation_kinds, dtype=np.int32)
    coarse_cell_source_ids = np.asarray(relation.source_global_ids, dtype=np.int64)
    nested_coarsened_cells = set(
        int(value)
        for value in coarse_cell_source_ids[
            coarse_cell_relation == int(EntityLineageKind.COARSENED_INTO)
        ]
    )
    missing_nested_cells = (witnessed_source_cells & nested_coarsened_cells) - set(
        coarsening_reference
    )
    if missing_nested_cells:
        raise ValueError(
            "Source-boundary chart coarsening lacks an exact nested child-to-parent map."
        )
    if chart_dimension < top_dimension:
        facet_lineage = lineage.entity_lineage(chart_dimension)
        source_facet_ids = np.asarray(facet_lineage.source_global_ids, dtype=np.int64)
        target_facet_ids = np.asarray(facet_lineage.target_global_ids, dtype=np.int64)
        facet_kinds = np.asarray(facet_lineage.relation_kinds, dtype=np.int32)
        for source_id, target_id, kind in zip(
            source_facet_ids, target_facet_ids, facet_kinds, strict=True
        ):
            source_entity, target_entity, relation_kind = (
                int(source_id),
                int(target_id),
                int(kind),
            )
            if relation_kind in (
                int(EntityLineageKind.PRESERVED),
                int(EntityLineageKind.REFINED_FROM),
                int(EntityLineageKind.RELOCATED),
            ):
                target_to_source_entity[target_entity] = source_entity
            if relation_kind in (
                int(EntityLineageKind.PRESERVED),
                int(EntityLineageKind.COARSENED_INTO),
                int(EntityLineageKind.RELOCATED),
            ):
                previous = coarsened_source_to_target_entity.get(source_entity)
                if previous is not None and previous != target_entity:
                    raise ValueError(
                        "One coarsened chart entity has multiple target ancestors."
                    )
                coarsened_source_to_target_entity[source_entity] = target_entity
        missing = witnessed_source_entities - (
            set(target_to_source_entity.values()) | set(coarsened_source_to_target_entity)
        )
        if missing:
            raise ValueError("A source chart entity has no exact target lineage.")
    elif not witnessed_source_cells <= (
        set(parent_by_target.values()) | set(coarsening_reference)
    ):
        raise ValueError("A source chart cell has no exact target lineage.")
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    entity_lookup: dict[tuple[int, ...], int] = {}
    if chart_dimension < top_dimension:
        keys = entity_keys(target, chart_dimension)
        identifiers = np.asarray(
            target.entity_set(chart_dimension).entity_ids, dtype=np.int64
        )
        entity_lookup = {
            tuple(int(value) for value in key): int(identifier)
            for key, identifier in zip(keys, identifiers, strict=True)
        }
    candidates: dict[
        tuple[int, str, str, tuple[str, ...]], dict[tuple[int, int], list[dict[str, Any]]]
    ] = {}
    parameter_charts: dict[
        tuple[object, ...], tuple[tuple[Fraction, ...], ...] | None
    ] = {}
    source_reference_by_kind: dict[str, tuple[tuple[Fraction, ...], ...]] = {}
    source_chart_ids = witness.source_chart_ids
    source_entity_keys = witness.source_entity_ids
    source_occurrence_paths = witness.occurrence_paths
    source_parameter_tokens = witness.source_parameter_rational_tokens
    source_orientations: dict[tuple[object, ...], int] = {}
    target_orientations: dict[tuple[object, ...], int] = {}
    refined_target_orientations: dict[tuple[object, ...], int] = {}
    chart_weight_cache: dict[tuple[object, ...], tuple[Fraction, ...] | None] = {}
    mixed_transform_tokens = {
        child: reference_tokens((*matrix, offset))
        for child, (matrix, offset) in mixed_reference_transforms.items()
    }
    mapped_charts: dict[tuple[object, ...], tuple[tuple[Fraction, ...], ...]] = {}
    for block in target.blocks:
        topology = reference_cell_topology(block.cell_kind)
        exact_topology_vertices = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in topology.vertices
        )
        parent_corners_by_local: dict[int, tuple[tuple[Fraction, ...], ...]] = {
            -1: exact_topology_vertices
        }
        cell_vertices = np.asarray(block.vertices, dtype=np.int64)
        target_cell_ids = np.asarray(block.global_ids, dtype=np.int64)
        for cell_row, target_cell_id_raw in enumerate(target_cell_ids):
            target_cell_id = int(target_cell_id_raw)
            coarsened_sources = coarsened_by_target.get(target_cell_id)
            if coarsened_sources is not None:
                for source_cell_id in coarsened_sources:
                    coarse_id, exact_cell = coarsening_reference[source_cell_id]
                    if coarse_id != target_cell_id:
                        raise ValueError(
                            "Coarsening chart map targets a different parent cell."
                        )
                    source_owner = source_cells.get(source_cell_id)
                    if source_owner is None:
                        raise ValueError(
                            "Coarsening chart map names an absent source cell."
                        )
                    source_block = source_owner[2]
                    if source_block.cell_kind != block.cell_kind:
                        raise ValueError(
                            "Coarsening chart ancestry changes its simplex family."
                        )
                    source_reference_vertices = source_reference_by_kind.get(
                        source_block.cell_kind
                    )
                    if source_reference_vertices is None:
                        source_topology = reference_cell_topology(source_block.cell_kind)
                        source_reference_vertices = tuple(
                            tuple(Fraction(float(value)) for value in point)
                            for point in np.asarray(
                                source_topology.vertices, dtype=np.float64
                            )
                        )
                        source_reference_by_kind[source_block.cell_kind] = (
                            source_reference_vertices
                        )
                    for old_row in source_rows_by_cell.get(source_cell_id, ()):
                        source_entity_id = int(source_entity_ids[old_row])
                        target_entity_id = target_cell_id
                        local_entity = -1
                        if chart_dimension < top_dimension:
                            target_entity_id = coarsened_source_to_target_entity.get(
                                source_entity_id, -1
                            )
                            if target_entity_id < 0:
                                raise ValueError(
                                    "A coarsened source chart facet has no exact target entity."
                                )
                            matching_local_entities = []
                            for local, local_vertices in enumerate(
                                topology.entities[chart_dimension]
                            ):
                                global_vertices = sorted(
                                    int(
                                        target_vertex_ids[
                                            int(cell_vertices[cell_row, index])
                                        ]
                                    )
                                    for index in local_vertices
                                )
                                key = tuple(
                                    (
                                        *global_vertices,
                                        *([-1] * (keys.shape[1] - len(global_vertices))),
                                    )
                                )
                                if entity_lookup.get(key) == target_entity_id:
                                    matching_local_entities.append(local)
                            if len(matching_local_entities) != 1:
                                raise ValueError(
                                    "A coarsened source chart facet has no unique parent local entity."
                                )
                            local_entity = matching_local_entities[0]
                        mixed_transform = mixed_reference_transforms.get(source_cell_id)
                        chart_key = (
                            witness.target_reference_rational_tokens[old_row],
                            source_block.cell_kind,
                            coarsening_tokens[source_cell_id],
                            mixed_transform_tokens.get(source_cell_id),
                            top_dimension,
                        )
                        target_reference = mapped_charts.get(chart_key)
                        if target_reference is None:
                            reference_points = []
                            for exact_point, exact_tokens in zip(
                                old_reference_exact[old_row],
                                witness.target_reference_rational_tokens[old_row],
                                strict=True,
                            ):
                                if mixed_transform is not None:
                                    matrix, offset = mixed_transform
                                    reference_points.append(
                                        tuple(
                                            offset[axis]
                                            + sum(
                                                (
                                                    matrix[axis][dimension]
                                                    * exact_point[dimension]
                                                    for dimension in range(top_dimension)
                                                ),
                                                Fraction(0),
                                            )
                                            for axis in range(top_dimension)
                                        )
                                    )
                                    continue
                                weight_key = (
                                    exact_tokens,
                                    source_block.cell_kind,
                                    top_dimension,
                                )
                                if weight_key not in chart_weight_cache:
                                    chart_weight_cache[weight_key] = (
                                        _simplex_chart_weights(
                                            exact_point,
                                            source_reference_vertices,
                                            top_dimension,
                                        )
                                    )
                                weights = chart_weight_cache[weight_key]
                                if weights is None:
                                    raise ValueError(
                                        "A source chart piece lies outside its exact coarsening cell map."
                                    )
                                reference_points.append(
                                    tuple(
                                        sum(
                                            (
                                                weights[corner] * exact_cell[corner][axis]
                                                for corner in range(len(weights))
                                            ),
                                            Fraction(0),
                                        )
                                        for axis in range(top_dimension)
                                    )
                                )
                            target_reference = tuple(reference_points)
                            mapped_charts[chart_key] = target_reference
                        parameters_exact = old_parameters_exact[old_row]
                        parameter_key = source_parameter_tokens[old_row]
                        if parameter_key not in source_orientations:
                            source_orientations[parameter_key] = _chart_orientation(
                                parameters_exact, chart_dimension
                            )
                        source_orientation = source_orientations[parameter_key]
                        if source_orientation == 0:
                            raise ValueError(
                                "A coarsened source chart piece is degenerate."
                            )
                        orientation_key = (chart_key, local_entity, block.cell_kind)
                        target_orientation = target_orientations.get(orientation_key)
                        if target_orientation is None:
                            if chart_dimension == 1:
                                target_orientation = 1
                            elif top_dimension == 2:
                                target_orientation = _chart_orientation(
                                    target_reference, 2
                                )
                            else:
                                from ..geometry._source_fidelity import (
                                    _face_reference_chart,
                                )

                                target_chart, _ = _face_reference_chart(
                                    block.cell_kind,
                                    local_entity,
                                    target_reference,
                                )
                                target_orientation = _chart_orientation(
                                    np.asarray(target_chart[0], dtype=np.float64), 2
                                )
                            target_orientations[orientation_key] = target_orientation
                        if target_orientation == 0:
                            raise ValueError(
                                "A coarsened source chart piece has degenerate target orientation."
                            )
                        chart_key = (
                            target_entity_id,
                            source_chart_ids[old_row],
                            source_entity_keys[old_row],
                            source_occurrence_paths[old_row],
                        )
                        parameter_vertices = _source_parameter_vertices(parameters_exact)
                        side = (target_cell_id, local_entity)
                        parent_corners = parent_corners_by_local.get(local_entity)
                        if parent_corners is None:
                            parent_corners = tuple(
                                exact_topology_vertices[int(local)]
                                for local in topology.entities[chart_dimension][
                                    local_entity
                                ]
                            )
                            parent_corners_by_local[local_entity] = parent_corners
                        candidates.setdefault(chart_key, {}).setdefault(side, []).append(
                            {
                                "cell_id": target_cell_id,
                                "entity_id": target_entity_id,
                                "local_entity": local_entity,
                                "reference": target_reference,
                                "parameters_exact": parameters_exact,
                                "orientation": source_orientation * target_orientation,
                                "vertices": parameter_vertices,
                                "source_row": old_row,
                                "parent_corners": parent_corners,
                                "cell_kind": block.cell_kind,
                            }
                        )
                continue
            map_record = maps.get(target_cell_id)
            if map_record is not None:
                map_witness, map_row, exact_cell = map_record
                source_cell_id = int(
                    np.asarray(map_witness.source_cell_ids, dtype=np.int64)[map_row]
                )
            else:
                source_cell_id = parent_by_target.get(target_cell_id)
                if source_cell_id is None:
                    if target_cell_id in source_cells:
                        raise ValueError(
                            "A changed source chart cell lacks exact reference ancestry."
                        )
                    continue
                if source_cell_id != target_cell_id:
                    raise ValueError(
                        "A boundary chart child has no exact cell reference map."
                    )
                exact_cell = tuple(
                    tuple(Fraction(float(value)) for value in point)
                    for point in np.asarray(topology.vertices, dtype=np.float64)
                )
            source_owner = source_cells.get(source_cell_id)
            if source_owner is None:
                raise ValueError("A boundary chart map names an absent source cell.")
            source_block = source.mesh.blocks[source_owner[0]]
            if (
                chart_dimension == top_dimension
                and source_cell_id not in witnessed_source_cells
            ):
                continue
            if chart_dimension == top_dimension:
                local_entities = ((-1, tuple(range(len(topology.vertices)))),)
            else:
                local_entities = tuple(
                    (local, tuple(int(value) for value in vertices))
                    for local, vertices in enumerate(topology.entities[chart_dimension])
                )
            for local_entity, local_vertices in local_entities:
                target_entity_id = target_cell_id
                source_entity_id = source_cell_id
                if chart_dimension < top_dimension:
                    global_vertices = sorted(
                        int(target_vertex_ids[int(cell_vertices[cell_row, local])])
                        for local in local_vertices
                    )
                    key = tuple(
                        (
                            *global_vertices,
                            *([-1] * (keys.shape[1] - len(global_vertices))),
                        )
                    )
                    target_entity_id = entity_lookup.get(key, -1)
                    source_entity_id = target_to_source_entity.get(target_entity_id, -1)
                if (
                    target_entity_id < 0
                    or source_entity_id < 0
                    or source_entity_id not in witnessed_source_entities
                ):
                    continue
                old_rows = source_cells_by_entity.get(
                    (source_cell_id, source_entity_id), ()
                )
                if not old_rows:
                    continue
                if chart_dimension == 1:
                    subfaces = (local_vertices,)
                elif chart_dimension == 2:
                    if len(local_vertices) == 3:
                        subfaces = (local_vertices,)
                    elif len(local_vertices) == 4:
                        subfaces = (
                            (local_vertices[0], local_vertices[1], local_vertices[2]),
                            (local_vertices[0], local_vertices[2], local_vertices[3]),
                        )
                    else:
                        raise ValueError(
                            "Source chart faces require triangular or quadrilateral cells."
                        )
                else:
                    raise ValueError(
                        "Only curve and surface source charts are supported."
                    )
                for subface in subfaces:
                    target_reference = tuple(
                        exact_topology_vertices[local] for local in subface
                    )
                    source_reference = tuple(exact_cell[local] for local in subface)
                    old_rows = source_cells_by_entity.get(
                        (source_cell_id, source_entity_id), ()
                    )
                    found_rows = []
                    for old_row in old_rows:
                        old_points = old_reference_exact[old_row]
                        parameter_key = (
                            source_reference,
                            old_points,
                            old_parameters_exact[old_row],
                        )
                        if parameter_key in parameter_charts:
                            parameters_exact = parameter_charts[parameter_key]
                            if parameters_exact is None:
                                continue
                        else:
                            weights = tuple(
                                _simplex_chart_weights(point, old_points, chart_dimension)
                                for point in source_reference
                            )
                            valid_weights = tuple(
                                value for value in weights if value is not None
                            )
                            if len(valid_weights) != len(weights):
                                parameter_charts[parameter_key] = None
                                continue
                            parameters_exact = tuple(
                                tuple(
                                    sum(
                                        (
                                            valid_weights[vertex][corner]
                                            * old_parameters_exact[old_row][corner][axis]
                                            for corner in range(chart_dimension + 1)
                                        ),
                                        Fraction(0),
                                    )
                                    for axis in range(chart_dimension)
                                )
                                for vertex in range(chart_dimension + 1)
                            )
                            parameter_charts[parameter_key] = parameters_exact
                        if _chart_orientation(parameters_exact, chart_dimension) == 0:
                            continue
                        orientation_key = (
                            block.cell_kind,
                            local_entity,
                            target_reference,
                        )
                        target_orientation = refined_target_orientations.get(
                            orientation_key
                        )
                        if target_orientation is None:
                            if chart_dimension == 1:
                                target_orientation = 1
                            elif top_dimension == 2:
                                target_orientation = _chart_orientation(
                                    target_reference, 2
                                )
                            else:
                                from ..geometry._source_fidelity import (
                                    _face_reference_chart,
                                )

                                target_chart, _ = _face_reference_chart(
                                    block.cell_kind,
                                    local_entity,
                                    target_reference,
                                )
                                target_orientation = _chart_orientation(
                                    np.asarray(target_chart[0], dtype=np.float64), 2
                                )
                            refined_target_orientations[orientation_key] = (
                                target_orientation
                            )
                        if target_orientation == 0:
                            continue
                        found_rows.append((old_row, parameters_exact, target_orientation))
                    if not found_rows:
                        if chart_dimension == 2:
                            from ..geometry._source_fidelity import _face_reference_chart

                            pieces = _split_refined_chart_triangle(
                                source_reference,
                                target_reference,
                                tuple(old_rows),
                                old_reference_exact,
                                old_parameters_exact,
                            )
                            for old_row, piece_reference, parameters_exact in pieces:
                                if top_dimension == 2:
                                    piece_orientation = _chart_orientation(
                                        piece_reference, 2
                                    )
                                else:
                                    target_chart, _ = _face_reference_chart(
                                        block.cell_kind, local_entity, piece_reference
                                    )
                                    piece_orientation = _chart_orientation(
                                        np.asarray(target_chart[0], dtype=np.float64), 2
                                    )
                                parameter_orientation = _chart_orientation(
                                    parameters_exact, 2
                                )
                                if piece_orientation == 0 or parameter_orientation == 0:
                                    raise ValueError(
                                        "A clipped source chart piece is degenerate."
                                    )
                                chart_key = (
                                    target_entity_id,
                                    witness.source_chart_ids[old_row],
                                    witness.source_entity_ids[old_row],
                                    witness.occurrence_paths[old_row],
                                )
                                candidates.setdefault(chart_key, {}).setdefault(
                                    (target_cell_id, local_entity), []
                                ).append(
                                    {
                                        "cell_id": target_cell_id,
                                        "entity_id": target_entity_id,
                                        "local_entity": local_entity,
                                        "reference": piece_reference,
                                        "parameters_exact": parameters_exact,
                                        "orientation": parameter_orientation
                                        * piece_orientation,
                                        "vertices": _source_parameter_vertices(
                                            parameters_exact
                                        ),
                                        "source_row": old_row,
                                    }
                                )
                            continue
                        raise ValueError(
                            "A target chart subface has no exact source-piece ancestor."
                        )
                    if len(found_rows) > 1:
                        first = found_rows[0]
                        if any(
                            witness.source_chart_ids[value[0]]
                            != witness.source_chart_ids[first[0]]
                            or witness.source_entity_ids[value[0]]
                            != witness.source_entity_ids[first[0]]
                            or witness.occurrence_paths[value[0]]
                            != witness.occurrence_paths[first[0]]
                            or (
                                witness.cad_plc is not None
                                and witness.cad_root_cell_ids[value[0]]
                                != witness.cad_root_cell_ids[first[0]]
                            )
                            or value[1] != first[1]
                            for value in found_rows[1:]
                        ):
                            raise ValueError(
                                "A target chart subface crosses source chart ancestry."
                            )
                        found_rows = [first]
                    old_row, parameters_exact, target_orientation = found_rows[0]
                    chart_key = (
                        target_entity_id,
                        witness.source_chart_ids[old_row],
                        witness.source_entity_ids[old_row],
                        witness.occurrence_paths[old_row],
                    )
                    side = (target_cell_id, local_entity)
                    parameter_vertices = _source_parameter_vertices(parameters_exact)
                    candidates.setdefault(chart_key, {}).setdefault(side, []).append(
                        {
                            "cell_id": target_cell_id,
                            "entity_id": target_entity_id,
                            "local_entity": local_entity,
                            "reference": target_reference,
                            "parameters_exact": parameters_exact,
                            "orientation": _chart_orientation(
                                parameters_exact, chart_dimension
                            )
                            * target_orientation,
                            "vertices": parameter_vertices,
                            "source_row": old_row,
                        }
                    )

    merged_weight_cache: dict[tuple[object, ...], tuple[Fraction, ...] | None] = {}

    def merged_pieces(rows: list[dict[str, Any]], /) -> list[dict[str, Any]]:
        """Merge the child pieces of one restored parent entity into its chart."""
        if len(rows) < 2 or any("parent_corners" not in value for value in rows):
            return rows
        corners = rows[0]["parent_corners"]
        local_entity = rows[0]["local_entity"]
        if chart_dimension == 1:
            target_orientation = 1
        elif top_dimension == 2:
            target_orientation = _chart_orientation(corners, 2)
        else:
            from ..geometry._source_fidelity import _face_reference_chart

            target_chart, _ = _face_reference_chart(
                rows[0]["cell_kind"], local_entity, corners
            )
            target_orientation = _chart_orientation(
                np.asarray(target_chart[0], dtype=np.float64), 2
            )
        point_parameters: dict[tuple[Fraction, ...], tuple[Fraction, ...]] = {}
        for value in rows:
            for point, parameter in zip(
                value["reference"], value["parameters_exact"], strict=True
            ):
                previous = point_parameters.setdefault(tuple(point), tuple(parameter))
                if previous != tuple(parameter):
                    raise ValueError(
                        "Coarsened source chart pieces disagree at a shared point."
                    )
        if any(corner not in point_parameters for corner in corners):
            raise ValueError("A restored chart entity corner has no source chart piece.")
        corner_parameters = tuple(point_parameters[corner] for corner in corners)
        corner_tokens = reference_tokens(corners)
        for point, parameter in point_parameters.items():
            point_tokens = tuple((value.numerator, value.denominator) for value in point)
            weight_key = (point_tokens, corner_tokens, chart_dimension)
            if weight_key not in merged_weight_cache:
                merged_weight_cache[weight_key] = _simplex_chart_weights(
                    point, corners, chart_dimension
                )
            weights = merged_weight_cache[weight_key]
            if weights is None or parameter != tuple(
                sum(
                    (
                        weights[corner] * corner_parameters[corner][axis]
                        for corner in range(chart_dimension + 1)
                    ),
                    Fraction(0),
                )
                for axis in range(chart_dimension)
            ):
                raise ValueError(
                    "Coarsened source chart pieces are not one exact affine parent chart."
                )
        orientation = (
            _chart_orientation(corner_parameters, chart_dimension) * target_orientation
        )
        if orientation == 0 or any(value["orientation"] != orientation for value in rows):
            raise ValueError("Coarsened source chart pieces disagree on orientation.")
        merged = dict(rows[0])
        merged.update(
            reference=corners,
            parameters_exact=corner_parameters,
            orientation=orientation,
            vertices=_source_parameter_vertices(corner_parameters),
        )
        return [merged]

    rows_to_publish: list[dict[str, Any]] = []
    occurrence_rows: dict[
        int, list[tuple[tuple[str, str, tuple[str, ...]], dict[str, Any]]]
    ] = {}
    occurrences_per_entity = Counter(key[0] for key in candidates)
    for chart_key, sides in candidates.items():
        side_values = []
        for side, side_rows in sides.items():
            # A parent entity may cross distinct source charts. Their exact
            # child pieces cannot each be merged into the whole parent chart;
            # retain them for the disjoint-occurrence and fidelity proofs below.
            rows = (
                side_rows
                if chart_dimension == 2 and occurrences_per_entity[chart_key[0]] > 1
                else merged_pieces(side_rows)
            )
            vertex_parameters: dict[int, tuple[Fraction, ...]] = {}
            for value in rows:
                for vertex_id, parameter in zip(
                    value["vertices"], value["parameters_exact"], strict=True
                ):
                    previous = vertex_parameters.get(int(vertex_id))
                    if previous is not None and previous != parameter:
                        raise ValueError(
                            "One target source edge has inconsistent chart values at a shared vertex."
                        )
                    vertex_parameters[int(vertex_id)] = parameter
            side_values.append((side, rows, vertex_parameters))
        if len(side_values) > 1:
            reference_values = side_values[0][2]
            if any(
                set(values) != set(reference_values)
                or any(values[key] != reference_values[key] for key in values)
                for _, _, values in side_values[1:]
            ):
                raise ValueError(
                    "Incident target cells disagree on source chart ancestry."
                )
        selected = min(side_values, key=lambda value: value[0])
        rows_to_publish.extend(selected[1])
        occurrence = (chart_key[1], chart_key[2], chart_key[3])
        occurrence_rows.setdefault(chart_key[0], []).extend(
            (occurrence, value) for value in selected[1]
        )
    for values in occurrence_rows.values():
        if len({key for key, _ in values}) > 1:
            if chart_dimension != 2:
                raise ValueError(
                    "One target chart entity has ambiguous source-chart occurrence ancestry."
                )
            _require_disjoint_chart_occurrences(values)
    del candidates, occurrence_rows
    if not rows_to_publish:
        raise ValueError("Transition removed every witnessed source chart stratum.")
    rows_to_publish.sort(
        key=lambda value: (
            value["entity_id"],
            value["cell_id"],
            value["local_entity"],
            value["vertices"],
        )
    )
    source_rows = [int(value["source_row"]) for value in rows_to_publish]
    implicit_cells = np.asarray(witness.implicit_cell_keys, dtype=np.int64)
    implicit_edges = np.asarray(witness.implicit_root_edge_keys, dtype=np.int64)
    implicit_cells_out = None if implicit_cells.size == 0 else implicit_cells[source_rows]
    implicit_edges_out = None if implicit_edges.size == 0 else implicit_edges[source_rows]
    return SourceBoundaryChartWitness(
        mesh_id=target.mesh_id,
        geometry_id=cell_geometry_id(geometry),
        topology_id=target.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        chart_dimension=chart_dimension,
        reference_dimension=target.topological_dimension,
        cell_global_ids=np.asarray(
            [value["cell_id"] for value in rows_to_publish], dtype=np.int64
        ),
        entity_global_ids=np.asarray(
            [value["entity_id"] for value in rows_to_publish], dtype=np.int64
        ),
        local_entity_indices=np.asarray(
            [value["local_entity"] for value in rows_to_publish], dtype=np.int32
        ),
        target_reference_vertices=np.fromiter(
            (
                float(value)
                for row in rows_to_publish
                for point in row["reference"]
                for value in point
            ),
            dtype=np.float64,
            count=len(rows_to_publish) * (chart_dimension + 1) * top_dimension,
        ).reshape(len(rows_to_publish), chart_dimension + 1, top_dimension),
        target_reference_rational_tokens=rational_chart_tokens(
            value["reference"] for value in rows_to_publish
        ),
        source_chart_ids=tuple(witness.source_chart_ids[row] for row in source_rows),
        source_entity_ids=tuple(witness.source_entity_ids[row] for row in source_rows),
        occurrence_paths=tuple(witness.occurrence_paths[row] for row in source_rows),
        source_parameters=np.fromiter(
            (
                float(value)
                for row in rows_to_publish
                for point in row["parameters_exact"]
                for value in point
            ),
            dtype=np.float64,
            count=len(rows_to_publish) * (chart_dimension + 1) * chart_dimension,
        ).reshape(len(rows_to_publish), chart_dimension + 1, chart_dimension),
        source_parameter_rational_tokens=rational_chart_tokens(
            value["parameters_exact"] for value in rows_to_publish
        ),
        orientations=np.asarray(
            [value["orientation"] for value in rows_to_publish], dtype=np.int8
        ),
        implicit_cell_keys=implicit_cells_out,
        implicit_root_edge_keys=implicit_edges_out,
        cad_plc=witness.cad_plc,
        cad_curve_association=cad_curve_association,
        cad_root_cell_ids=(
            witness.cad_root_cell_ids[source_rows]
            if witness.cad_plc is not None
            else None
        ),
    )


def _fidelity_premise(
    source: CellMeshingResult,
    inputs: MeshCertificationInputs | None,
    transition: CellGeometryTransition | None,
    /,
) -> ImplicitChartPremise | None:
    """Offer target acceptance the source's implicit-chart fidelity certificate.

    Rows equal to source rows are reused by identity; with the exact transition
    a nested restriction inherits the source bounds. Acceptance proves
    whatever the premise does not cover.
    """
    certification = source.certification
    if (
        inputs is None
        or certification is None
        or certification.fidelity is None
        or not isinstance(certification.fidelity.witness, SourceBoundaryChartWitness)
        or (
            certification.fidelity.chart_rows is None
            and (transition is None or certification.fidelity.status != "certified")
        )
    ):
        return None
    return ImplicitChartPremise(
        source.mesh, source.geometry, certification.fidelity, transition
    )


def _retarget_fidelity_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceFidelityWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    vertex_stencil: VertexInterpolationStencil | None = None,
) -> SourceFidelityWitness:
    if isinstance(witness, SurfaceChartWitness):
        if mixed_coarsening_maps:
            raise ValueError(
                "Triangle surface charts have no mixed volume coarsening maps."
            )
        return _retarget_surface_chart_witness(
            source,
            target,
            geometry,
            lineage,
            witness,
            reference_maps=reference_maps,
            coarsening=coarsening,
        )
    geometry_id = cell_geometry_id(geometry)
    if isinstance(witness, SourceBoundaryPointWitness):
        target_ids = set(int(value) for value in np.asarray(target.vertex_global_ids))
        if (
            not set(int(value) for value in np.asarray(witness.vertex_global_ids))
            <= target_ids
        ):
            raise ValueError(
                "A source-bound point correspondence lost its target vertex."
            )
        return SourceBoundaryPointWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            vertex_global_ids=np.asarray(witness.vertex_global_ids),
            source_entity_ids=witness.source_entity_ids,
            occurrence_paths=witness.occurrence_paths,
        )
    if isinstance(witness, SourceBoundaryChartWitness):
        return _retarget_source_boundary_chart_witness(
            source,
            target,
            geometry,
            lineage,
            witness,
            reference_maps=reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=mixed_coarsening_maps,
            vertex_stencil=vertex_stencil,
        )
    if isinstance(witness, SourceBoundaryDistanceWitness):
        same_coordinates = (
            np.array_equal(
                np.asarray(source.mesh.coordinates), np.asarray(target.coordinates)
            )
            and cell_geometry_id(source.geometry) == geometry_id
        )
        if source.mesh.topology_id != target.topology_id or not (
            same_coordinates or _same_volume_boundary_geometry(source.mesh, target)
        ):
            raise ValueError(
                "Distance-only source evidence requires unchanged target boundary geometry."
            )
        return SourceBoundaryDistanceWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            reverse_tolerance=witness.reverse_tolerance,
            target_facet_global_ids=np.asarray(witness.target_facet_global_ids),
        )
    if isinstance(witness, SurfaceEnvelopeDistanceWitness):
        unchanged = (
            source.mesh.topology_id == target.topology_id
            and cell_geometry_id(source.geometry) == geometry_id
            and np.array_equal(
                np.asarray(source.mesh.coordinates), np.asarray(target.coordinates)
            )
        )
        if unchanged:
            derived_witness = (
                None
                if witness.derived_witness is None
                else _rebind_surface_metric_witness(
                    witness.derived_witness, target, geometry
                )
            )
            vertex_ids = np.asarray(witness.target_vertex_global_ids)
            facet_ids = np.asarray(witness.target_facet_global_ids)
        else:
            # An edited target keeps the kernel bounds only through its chart
            # correspondence to the reproduced envelope. That chart follows the
            # exact lineage rule of every source-bound chart, and the complete
            # target exterior is rebound; validation recomposes the bounds.
            if witness.derived_witness is None:
                raise ValueError(
                    "Surface-envelope distance evidence without an envelope chart requires unchanged target coordinates."
                )
            derived_witness = _retarget_source_boundary_chart_witness(
                source,
                target,
                geometry,
                lineage,
                witness.derived_witness,
                reference_maps=reference_maps,
                coarsening=coarsening,
                mixed_coarsening_maps=mixed_coarsening_maps,
                vertex_stencil=vertex_stencil,
            )
            vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)[
                np.asarray(target.boundary_masks[0], dtype=np.bool_)
            ]
            facet_ids = np.asarray(target.entity_set(2).entity_ids, dtype=np.int64)[
                np.asarray(target.boundary_masks[2], dtype=np.bool_)
            ]
        if derived_witness is not None and not isinstance(
            derived_witness, SourceBoundaryChartWitness
        ):
            raise TypeError(
                "Surface-envelope derived witness must remain a source-bound chart."
            )
        return SurfaceEnvelopeDistanceWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            offset=witness.offset,
            spacing=witness.spacing,
            certificate_spacing=witness.certificate_spacing,
            envelope_mode=witness.envelope_mode,
            bounds=np.asarray(witness.bounds),
            envelope_vertices=np.asarray(witness.envelope_vertices),
            envelope_triangles=np.asarray(witness.envelope_triangles),
            target_vertex_global_ids=vertex_ids,
            target_facet_global_ids=facet_ids,
            reproduction=witness.reproduction,
            derived_source=witness.derived_source,
            derived_witness=derived_witness,
        )
    raise TypeError("No transition ancestry rule accepts this source fidelity witness.")


def _retarget_coverage_witness(
    original: MeshCertificationInputs,
    target_regions: np.ndarray | None,
    target_distance_witness: SourceFidelityWitness | None,
    transition: CellGeometryTransition,
    /,
) -> TubularProjectionCoverageTransportWitness:
    if original.cell_regions is None or target_regions is None:
        raise ValueError(
            "Projection coverage transport requires source and target region rows."
        )
    if not isinstance(target_distance_witness, SourceBoundaryDistanceWitness):
        raise ValueError(
            "Projection coverage transport requires a renewed source-distance witness."
        )
    source_witness = original.source_coverage_witness
    if isinstance(source_witness, TubularProjectionBoundaryWitness):
        if not isinstance(original.fidelity_witness, SourceBoundaryDistanceWitness):
            raise ValueError(
                "Direct projection coverage lacks its source-distance witness."
            )
        root_witness = source_witness
        root_distance = original.fidelity_witness
        transitions = (transition,)
        stages = (np.asarray(original.cell_regions), np.asarray(target_regions))
    elif isinstance(source_witness, TubularProjectionCoverageTransportWitness):
        if source_witness.target_distance_witness_id != getattr(
            original.fidelity_witness, "witness_id", None
        ):
            raise ValueError(
                "Prior projection coverage and current fidelity witness disagree."
            )
        if not np.array_equal(
            source_witness.stage_cell_regions[-1], np.asarray(original.cell_regions)
        ):
            raise ValueError("Prior projection coverage region endpoint is stale.")
        root_witness = source_witness.root_witness
        root_distance = source_witness.root_distance_witness
        transitions = (*source_witness.transitions, transition)
        stages = (*source_witness.stage_cell_regions, np.asarray(target_regions))
    else:
        raise TypeError(
            "No source coverage transport accepts this retained witness type."
        )
    return TubularProjectionCoverageTransportWitness(
        root_witness=root_witness,
        root_distance_witness=root_distance,
        transitions=transitions,
        stage_cell_regions=stages,
        target_distance_witness_id=target_distance_witness.witness_id,
    )


def _renew_transition_certification_inputs(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    transition: CellGeometryTransition | None = None,
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    coverage_renewal: PolyhedralCoverageRenewal | None = None,
    vertex_stencil: VertexInterpolationStencil | None = None,
    fidelity_witness_override: SourceFidelityWitness | None = None,
    renew_scoped_from_override: bool = False,
    computed_root: ComputedLayerCoreRoot | None = None,
) -> (
    tuple[
        MeshCertificationInputs,
        tuple[ValidatedSourceFidelityWitness, ...],
        tuple[GeometryAssociation, ...],
    ]
    | None
):
    """Rebuild target-bound acceptance inputs without reducing retained claims.

    Returns the inputs and the validations of their fidelity witnesses on
    ``target``; each witness is validated once here and the validations are
    handed on to target acceptance, which does not repeat them.
    """
    report = source.certification
    if report is None:
        if coverage_renewal is not None:
            raise ValueError("Coverage renewal requires retained source certification.")
        return None
    # The source acceptance is checked against its retained premises, not
    # recomputed: only the target's claims are proved anew below.
    report.require_current(source.mesh, source.geometry)
    original = report.inputs
    regions = _transition_regions(original, target, lineage)
    cad_records = original.native_cad_records
    cad_surface = None
    cad_tables: tuple[GeometryAssociation, ...] = ()
    if cad_records is not None:
        if regions is None:
            raise ValueError(
                "Native CAD association transfer requires material assignments."
            )
        cad_records, cad_surface, cad_tables = cad_records.retarget(
            source, lineage, target, regions, vertex_stencil
        )
    renewed_tokens: list[ValidatedSourceFidelityWitness] = []

    def renew_image(query: SourceBoundaryQuery, /) -> SourceBoundaryFaceImageWitness:
        from ..geometry._domain_boundary import MeshingDomainBoundarySource
        from .providers._native_layer_overlap import issue_layer_boundary_image_witness
        from .providers._native_sources import NativeLayerCoreSource

        feature_source = original.feature_source
        if type(feature_source) is not NativeLayerCoreSource:
            raise ValueError(
                "Image fidelity renewal requires its actual layer/core source."
            )
        if not isinstance(query, MeshingDomainBoundarySource):
            raise TypeError("Image fidelity renewal requires its domain boundary query.")
        renewed_query, renewed_witness, token = issue_layer_boundary_image_witness(
            feature_source,
            target,
            geometry,
            query,
            original.layer_core_root_geometry,
            source,
            lineage,
            computed_root=computed_root,
        )
        if renewed_query is not query:
            raise ValueError("Image fidelity renewal changed its retained source query.")
        renewed_tokens.append(token)
        return renewed_witness

    if coverage_renewal is not None and fidelity_witness_override is not None:
        raise ValueError(
            "Polyhedral coverage and surface fidelity renewals are mutually exclusive."
        )
    if coverage_renewal is not None:
        if not isinstance(coverage_renewal, PolyhedralCoverageRenewal):
            raise TypeError("coverage_renewal must be PolyhedralCoverageRenewal or None.")
        if (
            original.source_coverage_witness is None
            or not isinstance(original.fidelity_witness, SourceBoundaryDistanceWitness)
            or coverage_renewal.source_witness_id
            != original.source_coverage_witness.witness_id
            or coverage_renewal.source_distance_witness_id
            != original.fidelity_witness.witness_id
        ):
            raise ValueError(
                "Polyhedral coverage renewal does not bind the retained source witnesses."
            )
        fidelity: SourceFidelityWitness | None = coverage_renewal.target_distance_witness
    elif fidelity_witness_override is not None:
        if original.fidelity_witness is None:
            raise ValueError("A route cannot add an undeclared source-fidelity claim.")
        fidelity = fidelity_witness_override
    elif isinstance(original.fidelity_witness, SourceBoundaryFaceImageWitness):
        if original.source is None:
            raise ValueError("Image fidelity renewal lacks its original source query.")
        fidelity = renew_image(original.source)
    else:
        fidelity = (
            None
            if original.fidelity_witness is None
            else _retarget_fidelity_witness(
                source,
                target,
                geometry,
                lineage,
                original.fidelity_witness,
                reference_maps=reference_maps,
                coarsening=coarsening,
                mixed_coarsening_maps=mixed_coarsening_maps,
                vertex_stencil=vertex_stencil,
            )
        )
    coverage = None
    if original.source_coverage_witness is not None:
        if coverage_renewal is not None:
            coverage = coverage_renewal.target_witness
        elif isinstance(original.source_coverage_witness, PlcSourcePointWitness):
            if not isinstance(original.domain, (PiecewiseLinearDomain, AffinePlcDomain)):
                raise ValueError("PLC source points require their declared PLC domain.")
            coverage = renew_plc_source_point_witness(
                original.source_coverage_witness, original.domain, target, vertex_stencil
            )
        else:
            if transition is None:
                raise ValueError(
                    "Source coverage renewal requires a retained exact transition record."
                )
            coverage = _retarget_coverage_witness(original, regions, fidelity, transition)
    elif coverage_renewal is not None:
        raise ValueError(
            "Polyhedral coverage renewal cannot add an undeclared source claim."
        )
    from ..geometry._mapped_reference_boundary import MappedReferenceBoundarySource
    from ._layer_core_facet_authority import (
        issue_mapped_core_facet_witness,
        MappedCoreFacetAuthority,
    )
    from .providers._native_sources import NativeLayerCoreSource

    scoped_rows: list[ScopedFidelityInput] = []
    for query, witness, tolerance in original.scoped_fidelity:
        if (
            witness is original.fidelity_witness
            and query is original.source
            and fidelity is not None
            and coverage_renewal is None
            and (fidelity_witness_override is None or renew_scoped_from_override)
        ):
            scoped_rows.append((query, fidelity, tolerance))
        elif isinstance(witness, SourceBoundaryFaceImageWitness):
            scoped_rows.append((query, renew_image(query), tolerance))
        elif isinstance(query, MappedReferenceBoundarySource) and isinstance(
            query.authority, MappedCoreFacetAuthority
        ):
            feature_source = original.feature_source
            if type(feature_source) is not NativeLayerCoreSource:
                raise ValueError(
                    "Internal core chart renewal requires its actual source owner."
                )
            renewed = issue_mapped_core_facet_witness(
                feature_source,
                target,
                geometry,
                original.layer_core_root_geometry,
                query=query,
                computed_root=computed_root,
            )
            if renewed is None:
                raise ValueError(
                    "Internal core chart renewal lost its authored facet scope."
                )
            renewed_query, renewed_witness, token = renewed
            if renewed_query is not query:
                raise ValueError("Internal core chart renewal changed its source query.")
            scoped_rows.append((query, renewed_witness, tolerance))
            renewed_tokens.append(token)
        else:
            scoped_rows.append(
                (
                    query,
                    _retarget_fidelity_witness(
                        source,
                        target,
                        geometry,
                        lineage,
                        witness,
                        reference_maps=reference_maps,
                        coarsening=coarsening,
                        mixed_coarsening_maps=mixed_coarsening_maps,
                        vertex_stencil=vertex_stencil,
                    ),
                    tolerance,
                )
            )
    scoped = tuple(scoped_rows)
    validated = validate_fidelity_witnesses(
        target,
        geometry,
        original.source,
        fidelity,
        scoped,
        validated=tuple(renewed_tokens),
    )
    inputs = MeshCertificationInputs(
        target,
        geometry,
        original.schedule,
        source_id=original.source_id,
        source_revision=original.source_revision,
        domain=original.domain,
        cell_regions=regions,
        source=original.source,
        fidelity_tolerance=original.fidelity_tolerance,
        maximum_normal_deviation=original.maximum_normal_deviation,
        junction_vertices=_transition_junctions(original, target, lineage),
        protected_features=original.protected_features,
        scoped_fidelity=scoped,
        fidelity_witness=fidelity,
        feature_source=original.feature_source,
        layer_core_root_geometry=original.layer_core_root_geometry,
        source_coverage_witness=coverage,
        validated=validated,
        computed_root=computed_root,
        native_cad_surface=cad_surface,
        native_cad_records=cad_records,
    )
    return inputs, validated, cad_tables


def _compose_material_reference_maps(
    source: CellMeshingResult,
    target: CellMeshingResult,
    source_reference_maps: dict[str, ReferenceCellMapWitnesses],
    target_to_source_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    coarsening: NestedReferenceWitnesses | None = None,
) -> dict[str, ReferenceCellMapWitnesses]:
    source_blocks = {block.name: block for block in source.mesh.blocks}
    if set(source_reference_maps) != set(source_blocks):
        raise ValueError(
            "Material reference charts do not cover every current source block."
        )
    source_cell_ids: list[int] = []
    reference_cell_ids: list[int] = []
    reference_corners: list[tuple[tuple[Fraction, ...], ...]] = []
    reference_chart_rows: list[tuple[Any, ...]] = []
    source_kind: str | None = None
    reference_kind: str | None = None
    for block in source.mesh.blocks:
        witness = source_reference_maps[block.name]
        if witness.target_cell_kind != block.cell_kind or not np.array_equal(
            np.asarray(witness.target_cell_ids, dtype=np.int64),
            np.arange(block.cell_count),
        ):
            raise ValueError(
                "Material reference charts must use block-local current-source rows."
            )
        if source_kind is None:
            source_kind = witness.target_cell_kind
            reference_kind = witness.source_cell_kind
        if (source_kind, reference_kind) != (
            witness.target_cell_kind,
            witness.source_cell_kind,
        ):
            raise ValueError(
                "Material reference continuation requires one tetrahedral cell family."
            )
        source_cell_ids.extend(
            int(value) for value in np.asarray(block.global_ids, dtype=np.int64)
        )
        reference_cell_ids.extend(
            int(value) for value in np.asarray(witness.source_cell_ids, dtype=np.int64)
        )
        for mapping in nested_cell_reference_maps(witness):
            if mapping.arguments is None:
                raise ValueError(
                    "Material source reference maps lack exact chart expressions."
                )
            reference_chart_rows.append(mapping.arguments)
        reference_corners.extend(exact_reference_cell_vertices(witness))
    if source_kind is None or reference_kind is None:
        raise ValueError("A material transition requires nonempty volume cell endpoints.")
    current_to_reference = ReferenceCellMapWitnesses(
        np.arange(len(source_cell_ids), dtype=np.int64),
        np.asarray(reference_cell_ids, dtype=np.int64),
        source_kind,
        reference_kind,
        np.asarray(
            [
                [[float(value) for value in point] for point in cell]
                for cell in reference_corners
            ],
            dtype=np.float64,
        ),
        tuple(reference_corners),
        freeze_reference_chart_arguments(tuple(reference_chart_rows)),
    )
    target_blocks_by_name = {block.name: block for block in target.mesh.blocks}
    target_cell_rows = {
        int(identifier): (block.name, row)
        for block in target.mesh.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    rows_by_block: dict[
        str,
        dict[
            int,
            tuple[
                int,
                tuple[tuple[Fraction, ...], ...],
                tuple[Any, ...],
            ],
        ],
    ] = {block.name: {} for block in target.mesh.blocks}
    for target_to_source in target_to_source_maps:
        composed = compose_reference_cell_maps(
            target_to_source,
            current_to_reference,
            intermediate_cell_global_ids=source_cell_ids,
        )
        exact = exact_reference_cell_vertices(composed)
        arguments = composed.source_reference_chart_arguments
        if arguments is None:
            raise ValueError(
                "Composed material charts lost their exact chart expressions."
            )
        reference_ids = np.asarray(composed.source_cell_ids, dtype=np.int64)
        for row, target_id in enumerate(
            np.asarray(composed.target_cell_ids, dtype=np.int64)
        ):
            location = target_cell_rows.get(int(target_id))
            if location is None:
                raise ValueError("Material reference chart names an absent target cell.")
            block_name, block_row = location
            if composed.target_cell_kind != target_blocks_by_name[block_name].cell_kind:
                raise ValueError(
                    "Material reference chart names a different target cell family."
                )
            value = (int(reference_ids[row]), exact[row], arguments[row])
            previous = rows_by_block[block_name].get(block_row)
            if previous is not None and previous != value:
                raise ValueError("Target cell has conflicting material-reference charts.")
            rows_by_block[block_name][block_row] = value
    if coarsening is not None:
        # Restored parents have no chart into one source cell; their exact
        # reference chart is rebuilt from the charts of all their children.
        for block_name, witness in coarsen_reference_cell_maps(
            coarsening, source_reference_maps, source.mesh, target.mesh
        ).items():
            arguments = witness.source_reference_chart_arguments
            if arguments is None:
                raise ValueError(
                    "Coarsened material charts lost their exact chart expressions."
                )
            exact = exact_reference_cell_vertices(witness)
            reference_ids = np.asarray(witness.source_cell_ids, dtype=np.int64)
            for row, block_row in enumerate(
                np.asarray(witness.target_cell_ids, dtype=np.int64).tolist()
            ):
                value = (int(reference_ids[row]), exact[row], arguments[row])
                previous = rows_by_block[block_name].get(int(block_row))
                if previous is not None and previous != value:
                    raise ValueError(
                        "Target cell has conflicting material-reference charts."
                    )
                rows_by_block[block_name][int(block_row)] = value
    result: dict[str, ReferenceCellMapWitnesses] = {}
    for block in target.mesh.blocks:
        rows = rows_by_block[block.name]
        if set(rows) != set(range(block.cell_count)):
            raise ValueError(
                "Exact material-reference charts do not cover every target cell."
            )
        exact = tuple(rows[row][1] for row in range(block.cell_count))
        chart_arguments = freeze_reference_chart_arguments(
            tuple(rows[row][2] for row in range(block.cell_count))
        )
        result[block.name] = ReferenceCellMapWitnesses(
            np.arange(block.cell_count, dtype=np.int64),
            np.asarray([rows[row][0] for row in range(block.cell_count)], dtype=np.int64),
            block.cell_kind,
            reference_kind,
            np.asarray(
                [[[float(value) for value in point] for point in cell] for cell in exact],
                dtype=np.float64,
            ),
            exact,
            chart_arguments,
        )
    return result


def _extend_prior_volume_material_chain(
    prior_transition: CellMeshTransition | None,
    source: CellMeshingResult,
    target: CellMeshingResult,
    lineage: MeshLineage,
    /,
    *,
    material_reference: MaterialReferenceDeclaration | None = None,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    coarsening: NestedReferenceWitnesses | None = None,
    coordinate_transition: CellGeometryTransition | None = None,
) -> VolumeMaterialChain | None:
    if prior_transition is None and material_reference is None:
        return None
    chain = None if prior_transition is None else prior_transition.volume_material_chain
    prior_reference = (
        None if prior_transition is None else prior_transition.material_reference
    )
    if (
        material_reference is not None
        and prior_transition is not None
        and (chain is not None or prior_reference is not None)
    ):
        raise ValueError(
            "An explicit material reference seed is mutually exclusive with a prior material chain."
        )
    reference = material_reference if material_reference is not None else prior_reference
    if chain is None and reference is None:
        return None
    if source.certification is None or source.certification.coverage is None:
        raise ValueError("Material-reference renewal requires certified source coverage.")
    if prior_transition is not None and (
        prior_transition.target.result_id != source.result_id
        or prior_transition.target.mesh.mesh_id != source.mesh.mesh_id
        or cell_geometry_id(prior_transition.target.geometry)
        != cell_geometry_id(source.geometry)
    ):
        raise ValueError(
            "Prior material transition does not bind the current source result."
        )
    if chain is not None:
        if (
            reference is None
            or reference.declaration_id != chain.reference.declaration_id
        ):
            raise ValueError(
                "Prior material chain lacks its explicit material reference declaration."
            )
        previous = chain.maps[-1]
        if (
            previous.target_mesh.mesh_id != source.mesh.mesh_id
            or cell_geometry_id(previous.target_geometry)
            != cell_geometry_id(source.geometry)
            or chain.target_mesh_id != source.mesh.mesh_id
            or chain.target_geometry_id != cell_geometry_id(source.geometry)
        ):
            raise ValueError(
                "Retained material chain does not bind the current source geometry."
            )
        source_reference_maps = dict(previous.deformation.target_reference_maps)
        source_entities = previous.target_cell_entity_ids
        source_regions = previous.target_region_ids
        source_occurrences = previous.target_occurrence_paths
        map_policy = previous.policy
        integration_policy = previous.integration_policy
        if (
            previous.target_coverage.certificate_id
            != source.certification.coverage.certificate_id
        ):
            raise ValueError(
                "Retained material coverage is stale for the current source."
            )
    else:
        if reference is None:
            raise ValueError("Material reference declaration is absent.")
        if reference.root_mesh.mesh_id != source.mesh.mesh_id or cell_geometry_id(
            reference.root_geometry
        ) != cell_geometry_id(source.geometry):
            raise ValueError(
                "A seed material reference must be the exact accepted current source configuration."
            )
        source_reference_maps = dict(reference.identity_reference_maps)
        source_entities = reference.cell_entity_ids
        source_regions = reference.region_ids
        source_occurrences = reference.occurrence_paths
        map_policy = None
        integration_policy = None
        if (
            reference.root_coverage.certificate_id
            != source.certification.coverage.certificate_id
        ):
            raise ValueError(
                "Material reference coverage is stale for the current source."
            )
    reference = MaterialReferenceDeclaration.revalidate(
        reference,
        reference.root_mesh,
        reference.root_geometry,
        reference.source_map,
        reference.root_coverage,
        chart_parent=_material_layer_chart_parent(source, reference.root_geometry),
    )
    if (
        source.certification is None
        or target.certification is None
        or source.certification.coverage is None
        or target.certification.coverage is None
    ):
        raise ValueError(
            "Material-reference renewal requires certified source and target coverage."
        )
    source.certification.require_passed()
    target.certification.require_passed()
    source_coverage = source.certification.coverage
    target_coverage = target.certification.coverage
    source_inputs = source.certification.inputs
    if (
        reference.source_map.source_id,
        reference.source_map.source_revision,
    ) != (source_inputs.source_id, source_inputs.source_revision):
        raise ValueError(
            "Material reference source revision disagrees with source certification."
        )
    source_cell_ids = np.asarray(source_inputs.cell_global_ids, dtype=np.int64)
    mesh_source_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in source.mesh.blocks
        )
    )
    if not np.array_equal(source_cell_ids, mesh_source_ids):
        raise ValueError("Source material rows do not match canonical source cell order.")
    if not (
        len(source_entities) == source_cell_ids.size
        and len(source_regions) == source_cell_ids.size
        and len(source_occurrences) == source_cell_ids.size
    ):
        raise ValueError(
            "Material-reference identity rows do not cover the source endpoint."
        )
    if tuple(
        source_coverage.region_ids[int(value)]
        for value in np.asarray(source_coverage.cell_regions, dtype=np.int64)
    ) != tuple(source_regions):
        raise ValueError(
            "Material-reference regions differ from certified source assignments."
        )
    target_region_ids = tuple(
        target_coverage.region_ids[int(value)]
        for value in np.asarray(target_coverage.cell_regions, dtype=np.int64)
    )
    if target_region_ids != tuple(
        target_coverage.region_ids[int(value)]
        for value in np.asarray(target.certification.inputs.cell_regions, dtype=np.int64)
    ):
        raise ValueError(
            "Target material regions disagree with certified target assignments."
        )
    material_rows = propagate_material_association_rows(
        source.mesh,
        target.mesh,
        lineage,
        source_entities,
        source_regions,
        source_occurrences,
        target_region_ids,
    )
    target_cell_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in target.mesh.blocks
        )
    )
    if material_rows.target_cell_global_ids != tuple(target_cell_ids.tolist()):
        raise ValueError("Target material rows differ from canonical target cell order.")
    target_reference_maps = _compose_material_reference_maps(
        source, target, source_reference_maps, reference_maps, coarsening=coarsening
    )
    deformation = VolumeMaterialDeformation(
        reference,
        source.mesh,
        source.geometry,
        target.mesh,
        target.geometry,
        source_reference_maps=source_reference_maps,
        target_reference_maps=target_reference_maps,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        source_frame_id=source.coordinate_contract.spatial_id,
        target_frame_id=target.coordinate_contract.spatial_id,
        coordinate_transition=coordinate_transition,
        source_chart_parent=_material_layer_chart_parent(source, source.geometry),
        target_chart_parent=_material_layer_chart_parent(target, target.geometry),
    )
    material_map = VolumeMaterialMap(
        source.mesh,
        source.geometry,
        target.mesh,
        target.geometry,
        deformation,
        source_entities,
        material_rows.cell_entity_ids,
        source_regions,
        material_rows.region_ids,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        policy=map_policy,
        integration_policy=integration_policy,
        source_occurrence_paths=source_occurrences,
        target_occurrence_paths=material_rows.occurrence_paths,
        source_chart_parent=_material_layer_chart_parent(source, source.geometry),
        target_chart_parent=_material_layer_chart_parent(target, target.geometry),
    )
    return VolumeMaterialChain(
        (material_map,) if chain is None else (*chain.maps, material_map)
    )


class _NativeTarget(NamedTuple):
    target: CellMeshingResult
    transition: CellMeshTransition
    lineage: MeshLineage
    stencil: VertexInterpolationStencil
    transfer: FiniteElementTopologyTransfer | None
    surface_chart_witness: SurfaceChartWitness | SourceBoundaryChartWitness | None = None


def _mixed_geometry_for_target(
    source: CellMeshingResult,
    target: CellMesh,
    lineage: MeshLineage,
    outcome: MixedAdaptationOutcome,
    /,
) -> tuple[CellGeometrySpec, tuple[ReferenceCellMapWitnesses, ...]]:
    geometry = outcome.target_geometry
    if geometry is None:
        raise ValueError("Mixed adaptation did not retain target coordinate geometry.")
    direct_maps = _reference_map_rows(outcome.reference_maps)
    source_ids = set(int(value) for value in _cell_ids(source.mesh))
    target_ids = set(int(value) for value in _cell_ids(target))
    mapped_source_ids = {
        int(np.asarray(witness.source_cell_ids, dtype=np.int64)[row])
        for witness, row, _ in direct_maps.values()
    }
    if not mapped_source_ids <= source_ids:
        raise ValueError("Mixed reference maps name absent source cells.")
    coarsened_targets: set[int] = set()
    coarsening_pairs: set[tuple[int, int]] = set()
    for record in outcome.coarsening_maps:
        parent_id = record.parent_cell_id
        child_ids = np.asarray(record.child_cell_ids, dtype=np.int64)
        if (
            parent_id in coarsened_targets
            or parent_id not in target_ids
            or child_ids.size != len(record.child_reference_vertices)
            or not set(int(value) for value in child_ids) <= source_ids
        ):
            raise ValueError("Mixed coarsening maps do not bind source and target cells.")
        coarsened_targets.add(parent_id)
        coarsening_pairs.update((int(value), parent_id) for value in child_ids)
    if (
        direct_maps.keys() & coarsened_targets
        or (set(direct_maps) | coarsened_targets) != target_ids
    ):
        raise ValueError("Mixed reference and coarsening maps do not cover target cells.")
    cell_lineage = lineage.entity_lineage(target.topological_dimension)
    relation_sources = np.asarray(cell_lineage.source_global_ids, dtype=np.int64)
    relation_targets = np.asarray(cell_lineage.target_global_ids, dtype=np.int64)
    relation_kinds = np.asarray(cell_lineage.relation_kinds, dtype=np.int32)
    actual_coarsening_pairs = {
        (int(source_id), int(target_id))
        for source_id, target_id, relation_kind in zip(
            relation_sources, relation_targets, relation_kinds, strict=True
        )
        if int(relation_kind) == int(EntityLineageKind.COARSENED_INTO)
    }
    if actual_coarsening_pairs != coarsening_pairs:
        raise ValueError("Mixed coarsening maps disagree with finalized cell lineage.")
    elements = dict(zip(geometry.block_names, geometry.elements, strict=True))
    routes = dict(zip(geometry.block_names, geometry.geometry_dofs, strict=True))
    if geometry.source_map is None:
        rebound = CellGeometrySpec(
            elements,
            routes,
            geometry.coordinates,
            restriction_source=geometry.restriction_source,
        )
    else:
        rebound = CellGeometrySpec(
            elements,
            routes,
            geometry.coordinates,
            source_map=geometry.source_map,
            source_mesh=target,
            restriction_source=geometry.restriction_source,
        )
    rebound.resolve(target)
    return rebound, outcome.reference_maps


def _surface_metric_geometry_transition(
    source: CellMeshingResult,
    target: CellMesh,
    outcome: SurfaceMetricOutcome,
    /,
) -> CellGeometryTransition:
    reference_maps = outcome.geometry.reference_maps
    if not reference_maps:
        raise ValueError("Surface metric adaptation lacks exact source-reference maps.")
    fidelity_tolerance = (
        None
        if source.certification is None
        else source.certification.inputs.fidelity_tolerance
    )
    reconstruction_bound = 0.0 if fidelity_tolerance is None else fidelity_tolerance
    source_elements, _, _ = source.geometry.resolve(source.mesh)
    coordinate_degree = 1
    for element in source_elements:
        if not isinstance(element, ScalarCoordinateElement):
            raise ValueError("Surface reconstruction requires scalar H1 source maps.")
        coordinate_degree = max(coordinate_degree, element.degree)
    return CellGeometryTransition.reconstruct_surface(
        source.mesh,
        source.geometry,
        target,
        reference_map=reference_maps,
        maximum_displacement=reconstruction_bound,
        maximum_continuity_residual=reconstruction_bound,
        coordinate_degree=coordinate_degree,
    )


def _rebind_surface_metric_witness(
    witness: SurfaceChartWitness | SourceBoundaryChartWitness,
    target: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> SurfaceChartWitness | SourceBoundaryChartWitness:
    geometry_id = cell_geometry_id(geometry)
    target_ids = set(int(value) for value in _cell_ids(target))
    witness_ids = set(
        int(value) for value in np.asarray(witness.cell_global_ids, dtype=np.int64)
    )
    if witness.topology_id != target.topology_id or not witness_ids <= target_ids:
        raise ValueError(
            "Surface metric chart witness does not bind its reconstructed topology."
        )
    if isinstance(witness, SurfaceChartWitness):
        if witness_ids != target_ids:
            raise ValueError(
                "Surface chart witness must cover every reconstructed target cell."
            )
        return SurfaceChartWitness(
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            domain_id=witness.domain_id,
            cell_global_ids=witness.cell_global_ids,
            patches=witness.patches,
            charts=witness.charts,
            source_root_cell_ids=witness.source_root_cell_ids,
            source_piece_ids=witness.source_piece_ids,
            geometry_entity_ids=witness.geometry_entity_ids,
            occurrence_paths=witness.occurrence_paths,
            chart_rational_tokens=witness.chart_rational_tokens,
            root_mesh_cell_bindings=tuple(
                None
                if binding is None
                else SurfaceRootMeshCellBinding(
                    geometry_id, target.topology_id, binding.root_cell_global_id
                )
                for binding in witness.root_mesh_cell_bindings
            ),
        )
    if isinstance(witness, SourceBoundaryChartWitness):
        if witness.cad_curve_association is not None:
            witness.cad_curve_association.validate_target(target.entity_set(1))
        return SourceBoundaryChartWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            chart_dimension=witness.chart_dimension,
            reference_dimension=witness.reference_dimension,
            cell_global_ids=witness.cell_global_ids,
            entity_global_ids=witness.entity_global_ids,
            local_entity_indices=witness.local_entity_indices,
            target_reference_vertices=witness.target_reference_vertices,
            target_reference_rational_tokens=(witness.target_reference_rational_tokens),
            target_face_vertex_global_ids=witness.target_face_vertex_global_ids,
            source_chart_ids=witness.source_chart_ids,
            source_entity_ids=witness.source_entity_ids,
            occurrence_paths=witness.occurrence_paths,
            source_parameters=witness.source_parameters,
            source_parameter_rational_tokens=witness.source_parameter_rational_tokens,
            orientations=witness.orientations,
            implicit_cell_keys=(
                witness.implicit_cell_keys
                if witness.implicit_cell_keys.shape[0]
                else None
            ),
            implicit_root_edge_keys=(
                witness.implicit_root_edge_keys
                if witness.implicit_root_edge_keys.shape[0]
                else None
            ),
            cad_plc=witness.cad_plc,
            cad_curve_association=witness.cad_curve_association,
            cad_root_cell_ids=witness.cad_root_cell_ids,
        )
    raise TypeError("Unsupported surface metric chart witness.")


def _validated_source_chart_parent(
    source: CellMeshingResult, /
) -> ValidatedImplicitChartParent | None:
    certification = source.certification
    fidelity = None if certification is None else certification.fidelity
    if (
        fidelity is not None
        and isinstance(fidelity.witness, SourceBoundaryChartWitness)
        and (fidelity.chart_rows is not None or fidelity.status == "certified")
    ):
        return ValidatedImplicitChartParent(
            source.mesh, source.geometry, fidelity.source, fidelity
        )
    return None


def _layer_core_transfer_owner(
    transfer: AssociationTransfer | None, /
) -> NativeLayerCoreAssociationTransfer | None:
    """Resolve the unique original layer/core authority, including composition."""
    if isinstance(transfer, NativeLayerCoreAssociationTransfer):
        return transfer
    if not isinstance(transfer, ComposedAssociationTransfer):
        return None
    owners = tuple(
        owner
        for child in transfer.transfers
        if (owner := _layer_core_transfer_owner(child)) is not None
    )
    if len(owners) > 1:
        raise ValueError(
            "A mixed transition cannot combine multiple layer/core authorities."
        )
    return None if not owners else owners[0]


def _finalize_native(
    prepared: PreparedMeshAdaptation,
    edit: CellTopologyEdit,
    kind: MeshTransitionKind,
    /,
    *,
    conservative: bool,
    periodic_edge_lock: PeriodicRefinementEdgeLock | None = None,
    refinement_parent_cell_ids: ArrayLike | None = None,
    refinement_source_edge_ids: ArrayLike | None = None,
    refinement_edge_vertex_ids: ArrayLike | None = None,
    mixed_outcome: MixedAdaptationOutcome | None = None,
    polyhedral_outcome: PolyhedralAdaptationOutcome | None = None,
    surface_metric_outcome: SurfaceMetricOutcome | None = None,
    coverage_renewal: PolyhedralCoverageRenewal | None = None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None = None,
    validated_chart_parent: ValidatedImplicitChartParent | None = None,
) -> _NativeTarget:
    """Assemble, inherit organization and associations, certify, and bind transfer."""

    source = prepared.source
    source_certification = source.certification
    if validated_chart_parent is None:
        validated_chart_parent = _validated_source_chart_parent(source)
    validated_validity_parent = (
        None
        if source_certification is None
        else ValidatedCellValidityParent(source.audit.validity)
    )
    periodic_source = source.mesh.periodic_topology is not None
    if polyhedral_outcome is None:
        mesh, lineage, stencil = assemble_topology_edit(
            source.mesh,
            edit,
            numeric_version=f"adaptation:{prepared.prepared_id}",
            bind_periodic=not periodic_source,
        )
    else:
        mesh = polyhedral_outcome.target_mesh
        lineage = polyhedral_outcome.lineage
        stencil = polyhedral_outcome.vertex_stencil
        if (
            lineage.source_topology_id != source.mesh.topology_id
            or lineage.target_topology_id != mesh.topology_id
            or stencil.source_entity_set_id != source.mesh.entity_set(0).entity_set_id
            or stencil.target_entity_set_id != mesh.entity_set(0).entity_set_id
        ):
            raise ValueError(
                "Polyhedral adaptation outcome endpoints do not match the source."
            )
    coarsening = edit.coarsening
    exact_bisection_route = prepared.policy.route in (
        MeshAdaptationRoute.NATIVE_BISECTION,
        MeshAdaptationRoute.DEVICE_BISECTION,
    )
    if (
        coarsening is None
        and exact_bisection_route
        and isinstance(prepared.request, MarkedMeshAdaptation)
    ):
        hierarchy = prepared.request.hierarchy
        if hierarchy is not None and not isinstance(hierarchy, BisectionHierarchy):
            raise TypeError(
                "Native bisection hierarchy must be BisectionHierarchy or None."
            )
        if hierarchy is not None:
            coarsening = _bisection_coarsening_witness(source.mesh, mesh, edit, hierarchy)
    quotient_rows = None
    if polyhedral_outcome is not None:
        geometry = polyhedral_outcome.target_geometry
        geometry.resolve(mesh)
        reference_maps = ()
    elif mixed_outcome is not None:
        geometry, reference_maps = _mixed_geometry_for_target(
            source, mesh, lineage, mixed_outcome
        )
        if periodic_source:
            if not np.array_equal(
                np.asarray(mesh.vertex_global_ids, dtype=np.int64),
                np.asarray(edit.vertex_global_ids, dtype=np.int64),
            ):
                raise ValueError("Mixed exact vertex rows do not follow the target mesh.")
            quotient_rows = mixed_outcome.exact_vertex_coordinates
            if quotient_rows is None:
                raise ValueError(
                    "Periodic mixed geometry requires exact target vertices."
                )
    elif surface_metric_outcome is not None:
        geometry = CellGeometrySpec.affine(mesh)
        reference_maps = surface_metric_outcome.geometry.reference_maps
    else:
        mesh, geometry, reference_maps, quotient_rows = _restricted_target_geometry(
            source,
            mesh,
            edit,
            coarsening=coarsening,
            exact_source_vertices=exact_source_vertices,
        )
    if periodic_source:
        edit = edit._replace(coordinates=np.asarray(mesh.coordinates, dtype=np.float64))
        quotient_bank = _quotient_chart_bank(source, mesh, quotient_rows)
        if periodic_edge_lock is not None:
            if (
                refinement_parent_cell_ids is None
                or refinement_source_edge_ids is None
                or refinement_edge_vertex_ids is None
            ):
                raise ValueError(
                    "Periodic edge-locked adaptation lacks exact split-operation evidence."
                )
            candidate = stage_periodic_refinement_candidate(
                source.mesh,
                mesh,
                stencil,
                periodic_edge_lock,
                np.asarray(refinement_parent_cell_ids, dtype=np.int64),
                np.asarray(refinement_source_edge_ids, dtype=np.int64),
                np.asarray(refinement_edge_vertex_ids, dtype=np.int64),
                exact_coordinate_source=quotient_bank,
            )
            mesh, lineage, stencil = bind_periodic_topology_edit(
                source.mesh,
                mesh,
                stencil,
                edit,
                candidate.target.periodic_topology,
                exact_coordinate_source=quotient_bank,
            )
            if mesh.mesh_id != candidate.target.mesh_id:
                raise ValueError(
                    "Periodic candidate rebinding changed exact target mesh content."
                )
        else:
            if source.mesh.topological_dimension == 2 and all(
                block.cell_kind == "triangle" for block in mesh.blocks
            ):
                periodic_candidate = stage_periodic_topology_edit(
                    source.mesh, edit, exact_coordinate_source=quotient_bank
                )
                periodic_topology = (
                    None
                    if periodic_candidate is None
                    else periodic_candidate.periodic_topology
                )
            else:
                periodic_topology = periodic_topology_after_edit(
                    source.mesh,
                    mesh,
                    stencil,
                    exact_coordinate_source=quotient_bank,
                    quotient_history=(
                        None
                        if mixed_outcome is None
                        else mixed_outcome.hierarchy.periodic_quotient_history
                    ),
                )
            if periodic_topology is None:
                raise ValueError(
                    "Periodic topology transition did not retain its quotient descriptor."
                )
            mesh, lineage, stencil = bind_periodic_topology_edit(
                source.mesh,
                mesh,
                stencil,
                edit,
                periodic_topology,
                exact_coordinate_source=quotient_bank,
            )
        if mixed_outcome is not None:
            geometry, reference_maps = _mixed_geometry_for_target(
                source, mesh, lineage, mixed_outcome
            )
            require_periodic_geometry_face_maps(mesh, geometry)
        if quotient_rows is not None and mixed_outcome is None:
            geometry = _vertex_source_target_geometry(mesh, quotient_bank)
    transition_geometry = None
    surface_chart_witness = None
    linear_transfer = True
    if surface_metric_outcome is not None:
        relation = surface_metric_outcome.geometry.relation
        match relation:
            case SurfaceMetricGeometryRelation.NESTED_REFERENCE:
                transition_geometry = _surface_metric_geometry_transition(
                    source, mesh, surface_metric_outcome
                )
                mesh = transition_geometry.target_mesh
                geometry = transition_geometry.target_geometry
            case SurfaceMetricGeometryRelation.EXACT_PROJECTION:
                # Target vertices are exact source projections and cells need not nest
                # in source cells: the record binds the changed coordinate map without
                # reference maps, the target chart witness certifies source fidelity,
                # and the vertex stencil transfer preserves constants but not ambient
                # linear functions of the moved vertices.
                transition_geometry = _transition_geometry_record(source, mesh, geometry)
                linear_transfer = False
            case _:
                assert_never(relation)
        reference_maps = surface_metric_outcome.geometry.reference_maps
        edit = edit._replace(coordinates=np.asarray(mesh.coordinates, dtype=np.float64))
        surface_chart_witness = _rebind_surface_metric_witness(
            surface_metric_outcome.geometry.target_chart_witness, mesh, geometry
        )
        surface_metric_outcome = surface_metric_outcome._replace(
            geometry=surface_metric_outcome.geometry._replace(
                target_chart_witness=surface_chart_witness
            )
        )
    retained_inputs = (
        None if source.certification is None else source.certification.inputs
    )
    requires_source_transition = (
        retained_inputs is not None
        and retained_inputs.source_coverage_witness is not None
        and coverage_renewal is None
    )
    has_exact_reference_maps = (
        bool(reference_maps)
        or edit.refinement is not None
        or coarsening is not None
        or (mixed_outcome is not None and mixed_outcome.coarsening_partition is not None)
    )
    preserves_topology = source.mesh.topology_id == mesh.topology_id

    if surface_metric_outcome is None and (
        exact_bisection_route
        or requires_source_transition
        or has_exact_reference_maps
        or preserves_topology
    ):
        try:
            transition_geometry = _transition_geometry_record(
                source,
                mesh,
                geometry,
                reference_maps=reference_maps,
                refinement=edit.refinement,
                coarsening=coarsening,
                coarsening_partition=(
                    None if mixed_outcome is None else mixed_outcome.coarsening_partition
                ),
            )
        except ValueError as error:
            material_state_retained = prepared.prior_transition is not None and (
                prepared.prior_transition.volume_material_chain is not None
                or prepared.prior_transition.material_reference is not None
            )
            if (
                str(error)
                == "Exact reference maps do not prove source/target coordinate-map equality."
                and not exact_bisection_route
                and mixed_outcome is None
                and not _has_retained_source_claims(source)
                and not material_state_retained
            ):
                transition_geometry = None
                reference_maps = ()
            else:
                raise
    association_transfer = prepared.policy.association_transfer
    root = source.layer_core_root_geometry
    computed_root = None
    if (
        type(association_transfer) is NativeLayerCoreAssociationTransfer
        and root is not None
        and source.certification is not None
        and source.certification.inputs.feature_source is association_transfer.source
        and root.specification is association_transfer.specification
    ):
        computed_root = ComputedLayerCoreRoot.reprove(
            association_transfer.source, association_transfer.specification, root
        )
    implicit_fidelity_override = None
    if (
        prepared.policy.route is MeshAdaptationRoute.NATIVE_METRIC_3D
        and retained_inputs is not None
        and isinstance(retained_inputs.fidelity_witness, SourceBoundaryChartWitness)
        and retained_inputs.fidelity_witness.implicit_cell_keys.size
    ):
        from .providers._native_implicit import _implicit_remeshed_volume_chart_witness
        from .providers._native_sources import NativeImplicitSource

        implicit_source = retained_inputs.feature_source
        if (
            isinstance(implicit_source, NativeImplicitSource)
            and implicit_source.discovery is not None
        ):
            implicit_fidelity_override = _implicit_remeshed_volume_chart_witness(
                implicit_source, implicit_source.discovery, mesh, geometry
            )
    renewed_inputs = _renew_transition_certification_inputs(
        source,
        mesh,
        geometry,
        lineage,
        vertex_stencil=stencil,
        reference_maps=reference_maps,
        transition=transition_geometry,
        coarsening=coarsening,
        mixed_coarsening_maps=(
            () if mixed_outcome is None else mixed_outcome.coarsening_maps
        ),
        coverage_renewal=coverage_renewal,
        fidelity_witness_override=(
            implicit_fidelity_override
            if implicit_fidelity_override is not None
            else (
                surface_metric_outcome.geometry.target_chart_witness
                if surface_metric_outcome is not None
                and source.certification is not None
                and source.certification.inputs.fidelity_witness is not None
                else None
            )
        ),
        renew_scoped_from_override=implicit_fidelity_override is not None,
        computed_root=computed_root,
    )
    certification_inputs, validated_witnesses, cad_tables = (
        (None, (), ()) if renewed_inputs is None else renewed_inputs
    )
    patches, zones, labels, boundaries = _inherited_organization(source, mesh, lineage)
    column_certification = source.layer_core_column_certification
    if column_certification is not None:
        owner = _layer_core_transfer_owner(association_transfer)
        if owner is None or mixed_outcome is None or transition_geometry is None:
            raise ValueError(
                "Retained layer columns require exact source-bound mixed ancestry."
            )
        from ._layer_core_subdivision import renew_refined_column_certification

        column_certification = renew_refined_column_certification(
            owner.source,
            owner.specification,
            source,
            mesh,
            geometry,
            stencil,
            transition_geometry,
        )
    if (
        type(association_transfer) is NativeLayerCoreAssociationTransfer
        and computed_root is not None
    ):
        propagate_associations = partial(
            association_transfer._propagate_computed, computed_root=computed_root
        )
    elif association_transfer is not None:
        propagate_associations = association_transfer.propagate
    else:
        propagate_associations = None
    associations = (
        cad_tables
        if cad_tables
        and type(association_transfer) is BRepAssociationTransfer
        and association_transfer.source_namespaces[0]
        == (cad_tables[0].source_id, cad_tables[0].source_revision)
        else propagate_associations(
            source,
            lineage,
            mesh,
            vertex_stencil=stencil,
            geometry_transition=transition_geometry,
            target_fidelity_witness=(
                certification_inputs.fidelity_witness
                if certification_inputs is not None
                and isinstance(
                    certification_inputs.fidelity_witness,
                    (SourceBoundaryChartWitness, SourceBoundaryFaceImageWitness),
                )
                else None
            ),
            target_scoped_fidelity=(
                ()
                if certification_inputs is None
                else certification_inputs.scoped_fidelity
            ),
            validated_fidelity=validated_witnesses,
        )
        if propagate_associations is not None and source.associations
        else ()
    )
    if mixed_outcome is not None:
        source_kinds = {
            (value.source_id, value.source_revision, value.association_kind)
            for value in source.associations
        }
        target_kinds = {
            (value.source_id, value.source_revision, value.association_kind)
            for value in associations
        }
        if not source_kinds.issubset(target_kinds):
            raise ValueError(
                "Mixed adaptation association transfer omitted a source namespace or kind."
            )
    target_boundary = None
    if source.boundary is not None:
        if not isinstance(
            association_transfer,
            (
                ImplicitAssociationTransfer,
                SurfaceAssociationTransfer,
                PlcAssociationTransfer,
            ),
        ):
            raise TypeError(
                "Boundary remapping requires an implicit, surface, or PLC association transfer."
            )
        target_boundary = association_transfer.remap_boundary(source, lineage, mesh)
        if target_boundary is None:
            raise ValueError(
                "Association transfer did not produce a target boundary model."
            )
    surface_source = source.surface_source
    if surface_metric_outcome is not None and surface_source is not None:
        surface_source = target_surface_source(
            surface_source, mesh, geometry, associations, surface_metric_outcome
        )
    layer_curving_evidence = None
    if source.layer_curving_evidence is not None:
        target_chart_witness = _retarget_source_boundary_chart_witness(
            source,
            mesh,
            geometry,
            lineage,
            source.layer_curving_evidence.chart_witness,
            vertex_stencil=stencil,
            reference_maps=reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=(
                () if mixed_outcome is None else mixed_outcome.coarsening_maps
            ),
        )
        from ._layer_curving import renew_layer_curving_source_evidence

        layer_curving_evidence = renew_layer_curving_source_evidence(
            source.layer_curving_evidence,
            source.mesh,
            source.geometry,
            mesh,
            geometry,
            target_chart_witness,
            lineage,
            reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=(
                () if mixed_outcome is None else mixed_outcome.coarsening_maps
            ),
        )
    # The certified source embedding and the exact transition offer the target
    # its nested-restriction embedding theorem; acceptance proves it from
    # scratch when the theorem's premises do not hold.
    embedding_premise = (
        NestedRestrictionPremise(
            source.mesh,
            source.geometry,
            source.certification.embedding,
            transition_geometry,
        )
        if certification_inputs is not None
        and source.certification is not None
        and transition_geometry is not None
        and mesh.periodic_topology is None
        and coarsening is None
        and source.certification.embedding.status == "certified"
        else None
    )
    fidelity_premise = _fidelity_premise(
        source, certification_inputs, transition_geometry
    )
    if (
        coarsening is not None
        and fidelity_premise is not None
        and validated_chart_parent is not None
        and validated_chart_parent.ancestor is not None
        and validated_chart_parent.ancestor.certificate.chart_rows is not None
    ):
        # The retained original proof was mathematically replayed while
        # validating the refined parent. Reuse only exact matching row inputs;
        # changed coarsened rows still take the full proof route.
        validated_chart_parent = validated_chart_parent.ancestor
        fidelity_premise = ImplicitChartPremise(
            validated_chart_parent.mesh,
            validated_chart_parent.geometry,
            validated_chart_parent.certificate,
            None,
        )
    target = certify_cell_mesh(
        mesh,
        source.coordinate_contract,
        geometry=geometry,
        boundary=target_boundary,
        audit_policy=_acceptance_audit_policy(
            prepared.policy.audit_policy, certification_inputs
        ),
        certification_inputs=certification_inputs,
        validated_witnesses=validated_witnesses,
        embedding_premise=embedding_premise,
        fidelity_premise=fidelity_premise,
        validated_chart_parent=validated_chart_parent,
        patches=patches,
        zones=zones,
        labels=labels,
        attributes=(
            transfer_cell_markers(source.mesh, source.attributes, lineage, mesh)
            if mixed_outcome is not None
            or (
                isinstance(prepared.request, MarkedMeshAdaptation)
                and prepared.request.inherited_cell_markers
            )
            else ()
        ),
        associations=associations,
        surface_source=surface_source,
        region_boundary_evidence=boundaries,
        planar_embedding=source.planar_embedding,
        layer_curving_evidence=layer_curving_evidence,
        layer_core_carrier_witness=source.layer_core_carrier_witness,
        layer_core_overlap_stencils=source.layer_core_overlap_stencils,
        layer_core_column_certification=column_certification,
        layer_core_root_geometry=source.layer_core_root_geometry,
        computed_root=computed_root,
        validity_parent=validated_validity_parent,
    )
    return _finish_certified_native_target(
        prepared,
        mesh,
        target,
        kind,
        lineage,
        stencil,
        transition_geometry,
        reference_maps,
        coarsening,
        conservative=conservative,
        linear_transfer=linear_transfer,
        surface_chart_witness=surface_chart_witness,
    )


def _finish_certified_native_target(
    prepared: PreparedMeshAdaptation,
    mesh: CellMesh,
    target: CellMeshingResult,
    kind: MeshTransitionKind,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    transition_geometry: CellGeometryTransition | None,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None,
    /,
    *,
    conservative: bool,
    linear_transfer: bool,
    surface_chart_witness: SurfaceChartWitness | SourceBoundaryChartWitness | None,
) -> _NativeTarget:
    """Finish the original topology/transfer phase after target certification."""
    source = prepared.source
    if target.mesh.topology_id != mesh.topology_id:
        raise ValueError("Certification reordered the adapted topology.")
    material_chain = _extend_prior_volume_material_chain(
        prepared.prior_transition,
        source,
        target,
        lineage,
        material_reference=prepared.material_reference,
        reference_maps=reference_maps,
        coarsening=coarsening,
        coordinate_transition=transition_geometry,
    )
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        kind,
        vertex_stencil=stencil,
        geometry_transition=transition_geometry,
        volume_material_chain=material_chain,
    )
    transfer = _native_vertex_transfer(
        source.mesh,
        target.mesh,
        lineage,
        stencil,
        conservative=conservative,
        linear_transfer=linear_transfer,
    )
    return _NativeTarget(
        target, transition, lineage, stencil, transfer, surface_chart_witness
    )


def _native_vertex_transfer(
    source: CellMesh,
    target: CellMesh,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    /,
    *,
    conservative: bool,
    linear_transfer: bool,
) -> FiniteElementTopologyTransfer | None:
    """P1 vertex transfer of a stencil whose every target cell has source ancestry."""
    stencil_valid = np.asarray(stencil.valid, dtype=np.bool_)
    cell_lineage = lineage.entity_lineage(target.topological_dimension)
    target_cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in target.blocks)
    )
    related_target_cells = np.asarray(cell_lineage.target_global_ids, dtype=np.int64)
    created_target_cells = np.asarray(cell_lineage.created_target_ids, dtype=np.int64)
    has_cell_ancestry = (
        np.all(np.isin(target_cell_ids, related_target_cells))
        and not np.intersect1d(target_cell_ids, created_target_cells).size
    )
    if not (
        has_cell_ancestry
        and stencil.preserves_constants
        and np.all(np.any(stencil_valid, axis=1))
    ):
        return None
    try:
        return stencil.as_transfer(
            source.vertex_global_ids,
            source_topology_id=source.topology_id,
            target_topology_id=target.topology_id,
            preserves_linear=linear_transfer,
            conservative=conservative,
            source_coordinates=source.coordinates,
            target_coordinates=target.coordinates,
            source_measures=_p1_vertex_measures(source) if conservative else None,
            target_measures=_p1_vertex_measures(target) if conservative else None,
        )
    except ValueError as error:
        if str(error) not in (
            "Transfer claims linear preservation but moves coordinates.",
            "Transfer claims conservation but changes DOF measures.",
        ):
            raise
        return None


def _discard_exception_tracebacks(error: BaseException, /) -> None:
    """Release proof frames while retaining the exception and its causal chain."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        current.__traceback__ = None
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def _execute_bisection_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation):
        raise TypeError("Native bisection requires MarkedMeshAdaptation.")
    hierarchy = request.hierarchy
    if hierarchy is not None and not isinstance(hierarchy, BisectionHierarchy):
        raise TypeError("Native bisection hierarchy must be BisectionHierarchy or None.")
    policy = prepared.policy
    constraints = prepared.constraints
    # Replay before constructing the coarsening forest and edit. Defer a
    # replay failure until an actual edit is known: an unchanged request
    # does not consume a source proof.
    validated_chart_parent = None
    chart_replay_error = None
    if np.asarray(request.coarsen_cell_ids).size:
        try:
            validated_chart_parent = _validated_source_chart_parent(prepared.source)
        except Exception as error:
            _discard_exception_tracebacks(error)
            chart_replay_error = error
    outcome = execute_bisection(
        prepared.source.mesh,
        np.asarray(request.refine_cell_ids, dtype=np.int64),
        np.asarray(request.coarsen_cell_ids, dtype=np.int64),
        hierarchy=hierarchy,
        compatibility=policy.compatibility,
        protected_edges=constraints.protected_edge_keys,
        protected_vertices=constraints.protected_vertex_ids,
        cell_classes=constraints.cell_classes,
        facet_classes=constraints.facet_classes,
        periodic_edge_lock=request.periodic_edge_lock,
    )
    evidence = outcome.evidence
    refined = evidence.bisections > 0 or evidence.uniform_refinement_applied
    coarsened = evidence.coarsened_vertices > 0
    partial = (
        np.asarray(evidence.rejected_refinement_ids).size > 0
        or np.asarray(evidence.rejected_coarsening_ids).size > 0
    )
    if not refined and not coarsened:
        return _unchanged(
            prepared,
            evidence,
            outcome.hierarchy,
            status=MeshAdaptationStatus.PARTIAL
            if partial
            else MeshAdaptationStatus.UNCHANGED,
        )
    if chart_replay_error is not None:
        raise chart_replay_error
    match (refined, coarsened):
        case (True, False):
            kind = MeshTransitionKind.REFINE
        case (False, True):
            kind = MeshTransitionKind.COARSEN
        case _:
            kind = MeshTransitionKind.REMESH
    native = _finalize_native(
        prepared,
        outcome.edit,
        kind,
        conservative=not coarsened,
        validated_chart_parent=validated_chart_parent,
        periodic_edge_lock=request.periodic_edge_lock,
        refinement_parent_cell_ids=outcome.refinement_parent_cell_global_ids,
        refinement_source_edge_ids=outcome.refinement_source_edge_global_ids,
        refinement_edge_vertex_ids=outcome.refinement_edge_vertex_ids,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        evidence,
        outcome.hierarchy,
    )


def _mixed_execution_state(
    outcome: MixedAdaptationOutcome, /
) -> tuple[bool, bool, bool, bool]:
    """Derive the native mixed route's status from its actual outcome evidence."""
    evidence = outcome.evidence
    refinement_rejected = not np.all(
        np.isin(evidence.requested_refine_cell_ids, evidence.refined_cell_ids)
    )
    partial = bool(evidence.rejected_coarsening_ids.size) or refinement_rejected
    refined = bool(evidence.refined_cell_ids.size) or bool(evidence.closure_cell_ids.size)
    coarsened = bool(evidence.coarsened_cell_ids.size)
    schedule_changed = bool(evidence.schedule_changed_cell_ids.size)
    return bool(partial), refined, coarsened, schedule_changed


def _mixed_transition_kind(refined: bool, coarsened: bool, /) -> MeshTransitionKind:
    match (refined, coarsened):
        case (True, False):
            return MeshTransitionKind.REFINE
        case (False, True):
            return MeshTransitionKind.COARSEN
        case _:
            return MeshTransitionKind.REMESH


def _mixed_route_outcome(
    outcome: MixedAdaptationOutcome, native: _NativeTarget, partial: bool, /
) -> _RouteOutcome:
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        outcome.evidence,
        outcome.hierarchy,
        outcome.cell_content_transfer,
    )


def _resume_certified_mixed_outcome(
    prepared: PreparedMeshAdaptation,
    outcome: MixedAdaptationOutcome,
    edit: CellTopologyEdit,
    target: CellMeshingResult,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    transition_geometry: CellGeometryTransition,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    started: float,
    /,
) -> MeshAdaptationResult:
    """Continue the mixed owner's post-certification phase from actual retained data.

    The saved edit is independently reassembled and rebound; the supplied
    target, exact transition, lineage and stencil must be its actual contents.
    ``started`` is the measured start of this continuation, not a fabricated
    duration for the earlier interrupted operation.
    """
    from ..geometry._mesh_certificates import _same_tree_content

    if (
        type(prepared) is not PreparedMeshAdaptation
        or prepared.policy.route is not MeshAdaptationRoute.NATIVE_MIXED
        or type(outcome) is not MixedAdaptationOutcome
        or type(edit) is not CellTopologyEdit
        or type(target) is not CellMeshingResult
        or type(lineage) is not MeshLineage
        or type(stencil) is not VertexInterpolationStencil
        or type(transition_geometry) is not CellGeometryTransition
    ):
        raise TypeError("Saved mixed continuation requires its exact canonical owners.")
    rebuilt_prepared = PreparedMeshAdaptation(
        prepared.source,
        prepared.request,
        prepared.policy,
        prepared.constraints,
        prepared.prior_transition,
        prepared.material_reference,
    )
    if not _same_tree_content(rebuilt_prepared, prepared):
        raise ValueError(
            "Saved mixed preparation differs from its canonical owner fields."
        )
    if not _same_tree_content(edit, outcome.edit._replace(coordinates=edit.coordinates)):
        raise ValueError("Saved mixed edit differs from its original native outcome.")
    source = prepared.source
    if target.certification is None:
        raise ValueError("Saved mixed continuation requires a certified target.")
    target.certification.require_current(target.mesh, target.geometry)
    transition_geometry.require_bound(
        source.mesh, source.geometry, target.mesh, target.geometry
    )
    if not (
        (not reference_maps and transition_geometry.reference_map is None)
        or _same_tree_content(reference_maps, transition_geometry.reference_map)
    ):
        raise ValueError(
            "Saved mixed reference maps differ from their actual transition."
        )
    rebuilt_mesh, rebuilt_lineage, rebuilt_stencil = assemble_topology_edit(
        source.mesh,
        edit,
        numeric_version=target.mesh.numeric_version,
        bind_periodic=source.mesh.periodic_topology is None,
    )
    if source.mesh.periodic_topology is not None:
        topology = target.mesh.periodic_topology
        if topology is None:
            raise ValueError("Saved mixed target lost its actual periodic quotient.")
        rebuilt_mesh, rebuilt_lineage, rebuilt_stencil = bind_periodic_topology_edit(
            source.mesh,
            rebuilt_mesh,
            rebuilt_stencil,
            edit,
            topology,
            exact_coordinate_source=topology.exact_coordinate_source,
        )
    if (
        not _same_tree_content(rebuilt_mesh, target.mesh)
        or not _same_tree_content(rebuilt_lineage, lineage)
        or not _same_tree_content(rebuilt_stencil, stencil)
    ):
        raise ValueError(
            "Saved mixed target, lineage or stencil differs from its actual edit."
        )
    partial, refined, coarsened, schedule_changed = _mixed_execution_state(outcome)
    if not refined and not coarsened and not schedule_changed:
        raise ValueError(
            "A saved changed target requires an actual changed mixed outcome."
        )
    kind = _mixed_transition_kind(refined, coarsened)
    # These are the native mixed route's fixed arguments in _execute_mixed_route;
    # surface metric relocation is a different route and cannot enter here.
    native = _finish_certified_native_target(
        prepared,
        rebuilt_mesh,
        target,
        kind,
        rebuilt_lineage,
        rebuilt_stencil,
        transition_geometry,
        reference_maps,
        edit.coarsening,
        conservative=False,
        linear_transfer=True,
        surface_chart_witness=None,
    )
    return _adaptation_result(
        prepared, _mixed_route_outcome(outcome, native, partial), started
    )


def _execute_mixed_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation):
        raise TypeError("NATIVE_MIXED requires MarkedMeshAdaptation.")
    hierarchy = request.hierarchy
    if hierarchy is not None and not isinstance(hierarchy, MixedAdaptationHierarchy):
        raise TypeError(
            "NATIVE_MIXED hierarchy must be MixedAdaptationHierarchy or None."
        )
    mesh = prepared.source.mesh
    constraints = prepared.constraints
    protected_cells = _protected_scope_rows(mesh, prepared.policy.protected_scopes, 3)
    protected_faces = _protected_scope_rows(mesh, prepared.policy.protected_scopes, 2)
    root_mesh = (
        None
        if prepared.source.layer_core_root_geometry is None
        else prepared.source.layer_core_root_geometry.mesh
    )
    layer_owner = _layer_core_transfer_owner(prepared.policy.association_transfer)
    if (
        root_mesh is None
        and layer_owner is not None
        and layer_owner.source.mapped_domain is not None
    ):
        root_mesh = layer_owner.source.mapped_domain.reference_mesh
    if root_mesh is None and prepared.material_reference is not None:
        restriction = prepared.source.geometry.restriction_source
        candidate = prepared.material_reference.root_mesh
        if restriction is None or restriction.source_topology_id == candidate.topology_id:
            root_mesh = candidate
    outcome = adapt_mixed_mesh(
        mesh,
        refine_cell_ids=np.asarray(request.refine_cell_ids, dtype=np.int64),
        coarsen_cell_ids=np.asarray(request.coarsen_cell_ids, dtype=np.int64),
        hierarchy=hierarchy,
        cell_classes=constraints.cell_classes,
        protected_vertex_ids=constraints.protected_vertex_ids,
        protected_cell_ids=np.asarray(mesh.entity_set(3).entity_ids)[protected_cells],
        protected_edge_keys=constraints.protected_edge_keys,
        protected_face_keys=entity_keys(mesh, 2)[protected_faces],
        layer_columns=request.layer_columns,
        periodic_edge_lock=request.periodic_edge_lock,
        source_geometry=prepared.source.geometry,
        root_mesh=root_mesh,
    )
    evidence = outcome.evidence
    partial, refined, coarsened, schedule_changed = _mixed_execution_state(outcome)
    if not refined and not coarsened and not schedule_changed:
        return _unchanged(
            prepared,
            evidence,
            outcome.hierarchy,
            status=MeshAdaptationStatus.PARTIAL
            if partial
            else MeshAdaptationStatus.UNCHANGED,
        )
    kind = _mixed_transition_kind(refined, coarsened)
    native = _finalize_native(
        prepared,
        outcome.edit,
        kind,
        conservative=False,
        mixed_outcome=outcome,
    )
    return _mixed_route_outcome(outcome, native, partial)


def _target_metric(
    metric: MeshMetricField, target: CellMesh, values: np.ndarray, /
) -> MeshMetricField:
    vertices = target.entity_set(0)
    identifiers = np.asarray(target.vertex_global_ids, dtype=np.int64)
    order = np.argsort(identifiers, kind="stable")
    return MeshMetricField(
        MeshingScope(
            target.mesh_id,
            target.numeric_version,
            MeshingEntityKind.MESH,
            0,
            vertices.entity_set_id,
            identifiers,
        ),
        np.asarray(values, dtype=np.float64)[order],
        minimum_size=metric.minimum_size,
        maximum_size=metric.maximum_size,
        maximum_anisotropy=metric.maximum_anisotropy,
    )


def _metric_status(
    evidence: LocalMetricEvidence | DeviceMetricEvidence, topology: bool, /
) -> MeshAdaptationStatus:
    if evidence.converged:
        return MeshAdaptationStatus.COMPLETE
    if isinstance(evidence, LocalMetricEvidence) and evidence.rejected_uncertain:
        return MeshAdaptationStatus.NUMERICAL_STOP
    if evidence.stalled:
        return MeshAdaptationStatus.STALLED if topology else MeshAdaptationStatus.COMPLETE
    return MeshAdaptationStatus.NUMERICAL_STOP


@final
@dataclasses.dataclass(frozen=True)
class _ExactSourceVertices2D:
    carrier: np.ndarray
    authored_rows: tuple[tuple[Fraction, ...], ...] | None

    @cached_property
    def rows(self) -> tuple[tuple[Fraction, ...], ...]:
        if self.authored_rows is not None:
            return self.authored_rows
        return tuple((Fraction(float(x)), Fraction(float(y))) for x, y in self.carrier)


def _prepare_exact_source_2d(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[tuple[Fraction, ...], ...] | None, _ExactSourceVertices2D | None]:
    if mesh.periodic_topology is not None:
        return None, None
    points = np.asarray(mesh.coordinates, dtype=np.float64)
    if (
        geometry.source_map is None
        and geometry.exact_coordinate_bank is None
        and geometry.restriction_source is None
        and all(block.cell_kind == "triangle" for block in mesh.blocks)
    ):
        nodal = lagrange_element("triangle", 1)
        elements, routes, coordinates = geometry.resolve(mesh)
        if np.array_equal(np.asarray(coordinates, dtype=np.float64), points) and all(
            element is nodal
            and np.array_equal(np.asarray(route), np.asarray(block.vertices))
            for block, element, route in zip(mesh.blocks, elements, routes, strict=True)
        ):
            covered = np.zeros(points.shape[0], dtype=np.bool_)
            for block in mesh.blocks:
                covered[np.asarray(block.vertices)] = True
            if not np.all(covered):
                raise ValueError(
                    "Exact source geometry does not cover every metric vertex."
                )
            return None, _ExactSourceVertices2D(points, None)
    exact_rows = _metric_exact_source_vertices(mesh, geometry)
    return exact_rows, _ExactSourceVertices2D(points, exact_rows)


def _construct_metric_edit(
    prepared: PreparedMeshAdaptation, /
) -> tuple[LocalMetricOutcome, _ExactSourceVertices2D | None]:
    request = prepared.request
    policy = prepared.policy
    constraints = prepared.constraints
    topology = isinstance(request, MetricMeshAdaptation)
    authored_exact, exact_source = _prepare_exact_source_2d(
        prepared.source.mesh, prepared.source.geometry
    )
    outcome = execute_local_metric_adaptation(
        prepared.source.mesh,
        constraints.metric_values,
        cell_classes=constraints.cell_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        predicate_mode=resolve_host_predicate_mode(policy.predicate_mode),
        topology_operations=topology,
        relocation=policy.relocation,
        exact_source_points=authored_exact,
    )
    return outcome, exact_source


def _finish_metric_route(
    prepared: PreparedMeshAdaptation,
    outcome: LocalMetricOutcome,
    exact_source: _ExactSourceVertices2D | None,
    /,
) -> _RouteOutcome:
    request = prepared.request
    topology = isinstance(request, MetricMeshAdaptation)
    evidence = outcome.evidence
    status = _metric_status(evidence, topology)
    applied = (
        evidence.splits
        + evidence.collapses
        + evidence.flips
        + evidence.relocations
        + evidence.retriangulations
    )
    if applied == 0:
        # Retain whether the unchanged source satisfied the request or a
        # numerical/geometry obstruction prevented progress.
        return _unchanged(prepared, evidence, None, status=status)
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        exact_source_vertices=None if exact_source is None else exact_source.rows,
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        # ty: ignore[unresolved-attribute]
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        evidence,
        None,
    )


def _execute_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    outcome, exact_source = _construct_metric_edit(prepared)
    return _finish_metric_route(prepared, outcome, exact_source)


def _execute_tetra_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MetricMeshAdaptation):
        raise TypeError("The 3D tetra metric route requires MetricMeshAdaptation.")
    outcome = _construct_tetra_metric_edit(prepared, request)
    return _finish_tetra_metric_route(prepared, request, outcome)


def _plain_tetra_metric_controls(
    mesh: CellMesh, constraints: _AdaptationConstraints, /
) -> bool:
    if mesh.topological_dimension != 3:
        return False
    banks = (
        (constraints.cell_classes, mesh.entity_set(3).count, np.int64),
        (constraints.facet_classes, mesh.entity_set(2).count, np.int64),
        (constraints.edge_classes, mesh.entity_set(1).count, np.int64),
        (constraints.protected_edge_mask, mesh.entity_set(1).count, np.bool_),
        (constraints.fixed_vertex_mask, mesh.entity_set(0).count, np.bool_),
    )
    return all(
        bank.shape == (count,) and bank.dtype == dtype and not np.any(bank)
        for bank, count, dtype in banks
    )


def _construct_tetra_metric_edit(
    prepared: PreparedMeshAdaptation, request: MetricMeshAdaptation, /
) -> TetraMetricOutcome | TetraMetricEvidence:
    policy = prepared.policy
    constraints = prepared.constraints
    predicate_mode = resolve_host_predicate_mode(policy.predicate_mode)
    if _plain_tetra_metric_controls(prepared.source.mesh, constraints):
        unchanged = strict_plain_tetra_metric_noop(
            prepared.source, constraints.metric_values
        )
        if unchanged is not None:
            return unchanged
    return execute_tetra_metric_adaptation(
        prepared.source,
        constraints.metric_values,
        cell_classes=constraints.cell_classes,
        facet_classes=constraints.facet_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        predicate_mode=predicate_mode,
        topology_operations=True,
        relocation=policy.relocation,
        accepted_minimum_length=request.accepted_minimum_length,
    )


def _finish_tetra_metric_route(
    prepared: PreparedMeshAdaptation,
    request: MetricMeshAdaptation,
    outcome: TetraMetricOutcome | TetraMetricEvidence,
    /,
) -> _RouteOutcome:
    evidence = outcome if isinstance(outcome, TetraMetricEvidence) else outcome.evidence
    match evidence.status:
        case TetraMetricStatus.COMPLETE:
            status = MeshAdaptationStatus.COMPLETE
        case TetraMetricStatus.STALLED:
            status = MeshAdaptationStatus.STALLED
        case TetraMetricStatus.NUMERICAL_STOP:
            status = MeshAdaptationStatus.NUMERICAL_STOP
    applied = (
        evidence.splits
        + evidence.collapses
        + evidence.flips23
        + evidence.flips32
        + evidence.ring_reconnections
        + evidence.relocations
        + evidence.retriangulations
    )
    if applied == 0:
        return _unchanged(prepared, evidence, None, status=status)
    if isinstance(outcome, TetraMetricEvidence):
        raise RuntimeError("A tetrahedral no-op cannot report applied edits.")
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        exact_source_vertices=outcome.exact_source_vertices,
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        evidence,
        None,
    )


def _execute_surface_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
        raise TypeError("NATIVE_METRIC_SURFACE requires a metric or relocation request.")
    policy = prepared.policy
    constraints = prepared.constraints
    implicit_profile = None
    if prepared.source.surface_source is None:
        transfer = policy.association_transfer
        if not isinstance(transfer, ImplicitAssociationTransfer):
            raise TypeError(
                "Implicit surface metric adaptation requires ImplicitAssociationTransfer."
            )
        implicit_profile = transfer.profile
    controller = SurfaceMetricController(
        prepared.source,
        constraints.metric_values,
        resolve_host_predicate_mode(policy.predicate_mode),
        topology_operations=isinstance(request, MetricMeshAdaptation),
        relocation=policy.relocation,
        cell_classes=constraints.cell_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        implicit_profile=implicit_profile,
    )
    outcome = controller.stage()
    match outcome.status:
        case SurfaceMetricStatus.COMPLETE:
            status = MeshAdaptationStatus.COMPLETE
        case SurfaceMetricStatus.STALLED:
            status = MeshAdaptationStatus.STALLED
        case SurfaceMetricStatus.NUMERICAL_STOP:
            status = MeshAdaptationStatus.NUMERICAL_STOP
    evidence = outcome
    applied = outcome.splits + outcome.collapses + outcome.flips + outcome.relocations
    if applied == 0:
        return _unchanged(prepared, evidence, None, status=status)
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        surface_metric_outcome=outcome,
    )
    surface_chart_witness = native.surface_chart_witness
    if surface_chart_witness is None:
        raise ValueError("Surface metric finalization lost its target chart witness.")
    outcome = outcome._replace(
        geometry=outcome.geometry._replace(target_chart_witness=surface_chart_witness)
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        outcome,
        None,
        surface_chart_witness=surface_chart_witness,
    )


def _unknown_lineage(source: CellMesh, target: CellMesh, /) -> MeshLineage:
    """Provider remeshing: every target entity created, every source entity deleted."""

    records = []
    for dimension in range(source.topological_dimension + 1):
        source_entities = source.entity_set(dimension)
        target_entities = target.entity_set(dimension)
        empty = np.zeros((0,), dtype=np.int64)
        records.append(
            EntityLineage(
                dimension,
                source_entities.entity_set_id,
                target_entities.entity_set_id,
                empty,
                empty,
                np.zeros((0,), dtype=np.int32),
                created_target_ids=np.sort(np.asarray(target_entities.entity_ids)),
                deleted_source_ids=np.sort(np.asarray(source_entities.entity_ids)),
            )
        )
    return MeshLineage(source.topology_id, target.topology_id, tuple(records))


def _provider_outcome(
    prepared: PreparedMeshAdaptation,
    target: CellMeshingResult,
    metric: MeshMetricField | None,
    evidence: MmgAdaptationResult | OmegaHAdaptationResult,
    /,
) -> _RouteOutcome:
    source = prepared.source
    lineage = _unknown_lineage(source.mesh, target.mesh)
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        MeshTransitionKind.REMESH,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.COMPLETE,
        target,
        transition,
        lineage,
        None,
        None,
        metric,
        evidence,
        None,
    )


def _provider_association_transfer(
    transfer: AssociationTransfer | None, /
) -> BRepAssociationTransfer | None:
    if transfer is None or isinstance(transfer, BRepAssociationTransfer):
        return transfer
    raise TypeError("Provider routes require BRepAssociationTransfer.")


def _is_power_provider_label(name: str, /) -> bool:
    return name in ("interface", "internal_sheet", "internal_curve") or name.startswith(
        ("power-site:", "power-site-parent:", "power-component:")
    )


def _execute_polyhedral_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, PolyhedralAdaptationRequest):
        raise TypeError("NATIVE_POLYHEDRAL requires PolyhedralAdaptationRequest.")
    source = prepared.source
    mesh = source.mesh
    republish_regeneration = (
        request.operation is PolyhedralAdaptationOperation.REGENERATE
        and bool(source.attributes or source.associations)
    )
    protected_scopes = prepared.policy.protected_scopes
    protected_cells = _protected_scope_rows(mesh, protected_scopes, 3)
    protected_faces = _protected_scope_rows(mesh, protected_scopes, 2)
    if protected_cells.size:
        protected_faces = np.unique(
            np.concatenate((protected_faces, _closure_rows(mesh, 3, protected_cells, 2)))
        )
    protected_edges = _protected_scope_rows(mesh, protected_scopes, 1)
    if protected_faces.size:
        protected_edges = np.unique(
            np.concatenate((protected_edges, _closure_rows(mesh, 2, protected_faces, 1)))
        )
    protected_vertices = _protected_scope_rows(mesh, protected_scopes, 0)
    if protected_edges.size:
        protected_vertices = np.unique(
            np.concatenate(
                (protected_vertices, _closure_rows(mesh, 1, protected_edges, 0))
            )
        )
    user_labels = (
        tuple(
            label for label in source.labels if not _is_power_provider_label(label.name)
        )
        if republish_regeneration
        else ()
    )
    certification_inputs = (
        None if source.certification is None else source.certification.inputs
    )
    source_coverage_witness = (
        None
        if certification_inputs is None
        else certification_inputs.source_coverage_witness
    )
    source_distance_witness = None
    source_coverage_profile = None
    if source_coverage_witness is not None:
        if not isinstance(
            source_coverage_witness,
            (
                TubularProjectionBoundaryWitness,
                TubularProjectionCoverageTransportWitness,
            ),
        ):
            raise ValueError(
                "Polyhedral coverage renewal transports only tubular-projection coverage."
            )
        if certification_inputs is None or not isinstance(
            certification_inputs.fidelity_witness, SourceBoundaryDistanceWitness
        ):
            raise ValueError(
                "Polyhedral coverage renewal requires a retained source distance witness."
            )
        if not isinstance(certification_inputs.domain, AnalyticImplicitProfile):
            raise ValueError(
                "Polyhedral coverage renewal requires its retained analytic profile."
            )
        source_distance_witness = certification_inputs.fidelity_witness
        source_coverage_profile = certification_inputs.domain
    outcome = adapt_polyhedral_mesh(
        mesh,
        request,
        source_geometry=source.geometry,
        cell_classes=(
            _cell_classes(
                mesh,
                (
                    *(zone.scope for zone in source.zones),
                    *(
                        label.scope
                        for label in user_labels
                        if label.scope.entity_dimension == 3
                    ),
                ),
            )
            if republish_regeneration
            else prepared.constraints.cell_classes
        ),
        protected_vertex_ids=np.asarray(mesh.entity_set(0).entity_ids)[
            protected_vertices
        ],
        protected_edge_ids=np.asarray(mesh.entity_set(1).entity_ids)[protected_edges],
        protected_face_ids=np.asarray(mesh.entity_set(2).entity_ids)[protected_faces],
        protected_cell_ids=np.asarray(mesh.entity_set(3).entity_ids)[protected_cells],
        source_coverage_witness=source_coverage_witness,
        source_distance_witness=source_distance_witness,
        source_coverage_profile=source_coverage_profile,
    )
    evidence = outcome.evidence
    if not evidence.changed_cell_ids.size:
        return _unchanged(
            prepared, evidence, outcome.hierarchy, status=MeshAdaptationStatus.UNCHANGED
        )
    if republish_regeneration:
        from .._meshcore import meshcore_identity
        from ._canonical import _accept_native_construction, _NATIVE_PROVIDER
        from .providers._native import NativeMeshingProvider
        from .providers._native_options import NativeMeshingOptions
        from .providers._native_polyhedral import _PreparedNativePolyhedral

        if (
            outcome.construction is None
            or request.regeneration_source is None
            or request.volume_specification is None
        ):
            raise ValueError("Regeneration omitted its authored construction.")
        plan = NativeMeshingProvider(
            NativeMeshingOptions(
                "plc_restricted_power",
                polyhedral_schedule=request.schedule,
            )
        ).plan(
            request.regeneration_source,
            request.volume_specification,
            coordinate_contract=source.coordinate_contract,
        )
        if not isinstance(plan.prepared, _PreparedNativePolyhedral):
            raise TypeError("Regeneration requires the native polyhedral publisher.")
        construction = plan.prepared.publish(outcome.construction)
        if user_labels:
            published_names = {label.name for label in construction.organization.labels}
            inherited_user_labels: list[MeshLabel] = []
            for label in user_labels:
                if label.name in published_names:
                    raise ValueError(
                        f"Regenerated power publication already owns label {label.name!r}."
                    )
                inherited_user_labels.append(
                    MeshLabel(
                        label.name,
                        _inherited_scope(
                            label.scope,
                            outcome.lineage,
                            outcome.target_mesh,
                            label.name,
                        ),
                    )
                )
            construction = dataclasses.replace(
                construction,
                organization=dataclasses.replace(
                    construction.organization,
                    labels=(
                        *construction.organization.labels,
                        *inherited_user_labels,
                    ),
                ),
            )
        target = _accept_native_construction(
            construction,
            request.volume_specification,
            _NATIVE_PROVIDER,
            meshcore_identity(),
            canonical_fingerprint(
                {
                    "kind": "polyhedral-regeneration-publication",
                    "plan": plan.plan_id,
                    "request": request.request_id,
                    "construction": outcome.construction.construction_id,
                    "target_mesh": outcome.target_mesh.mesh_id,
                }
            ),
            plan.route,
        )
        native = _finish_certified_native_target(
            prepared,
            outcome.target_mesh,
            target,
            MeshTransitionKind.REMESH,
            outcome.lineage,
            outcome.vertex_stencil,
            None,
            (),
            None,
            conservative=False,
            linear_transfer=False,
            surface_chart_witness=None,
        )
    else:
        native = _finalize_native(
            prepared,
            outcome.edit,
            MeshTransitionKind.REMESH,
            conservative=False,
            polyhedral_outcome=outcome,
            coverage_renewal=outcome.coverage_renewal,
        )
    return _RouteOutcome(
        MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        evidence,
        outcome.hierarchy,
        None,
        outcome.conservative_remap,
    )


def _execute_mmg_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    policy = prepared.policy
    provider = policy.provider
    # ty: ignore[unresolved-attribute]
    plan = provider.plan(
        prepared.source,
        # ty: ignore[unresolved-attribute]
        metric=prepared.request.metric,
        required=policy.protected_scopes,
        # ty: ignore[invalid-argument-type]
        options=policy.provider_options,
        audit_policy=policy.audit_policy,
        association_transfer=_provider_association_transfer(policy.association_transfer),
    )
    # ty: ignore[invalid-argument-type, missing-argument, unresolved-attribute]
    result = provider.execute(plan)
    # ty: ignore[unresolved-attribute]
    return _provider_outcome(prepared, result.mesh, result.metric, result)


def _execute_omega_h_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    policy = prepared.policy
    # ty: ignore[unresolved-attribute]
    result = policy.provider.execute(
        # ty: ignore[invalid-argument-type]
        prepared.source,
        # ty: ignore[too-many-positional-arguments, unresolved-attribute]
        prepared.request.metric,
        # ty: ignore[invalid-argument-type, unknown-argument]
        options=policy.provider_options,
        # ty: ignore[unknown-argument]
        association_transfer=_provider_association_transfer(policy.association_transfer),
    )
    # ty: ignore[unresolved-attribute]
    if result.target is None:
        raise ValueError("A serial Omega_h adaptation must return its target.")
    # ty: ignore[unresolved-attribute]
    return _provider_outcome(prepared, result.target, result.metric, result)


def project_hp_lineage(
    source: FiniteElementHPEpoch,
    target: FiniteElementHPEpoch,
    lineage: FiniteElementHPLineage,
    /,
) -> MeshLineage:
    """Project fixed-capacity hp slot lineage onto the epochs' active cell meshes."""

    if not isinstance(source, FiniteElementHPEpoch) or not isinstance(
        target, FiniteElementHPEpoch
    ):
        raise TypeError("source and target must be FiniteElementHPEpoch.")
    if not isinstance(lineage, FiniteElementHPLineage):
        raise TypeError("lineage must be FiniteElementHPLineage.")
    if (
        lineage.source_topology_id != source.topology.topology_id
        or lineage.target_topology_id != target.topology.topology_id
    ):
        raise ValueError("hp lineage endpoints do not match the supplied epochs.")
    valid = np.asarray(lineage.valid, dtype=np.bool_)
    source_slots = np.asarray(lineage.source_slots, dtype=np.int32)[valid]
    target_slots = np.asarray(lineage.target_slots, dtype=np.int32)[valid]
    source_ids = np.asarray(source.topology.cell_global_ids, dtype=np.int64)[source_slots]
    target_ids = np.asarray(target.topology.cell_global_ids, dtype=np.int64)[target_slots]
    kinds = np.full(source_ids.shape, int(EntityLineageKind.PRESERVED), dtype=np.int32)
    refinement = np.asarray(lineage.relation_mask("refinement"), dtype=np.bool_)[valid]
    coarsening = np.asarray(lineage.relation_mask("coarsening"), dtype=np.bool_)[valid]
    kinds[refinement] = int(EntityLineageKind.REFINED_FROM)
    kinds[coarsening] = int(EntityLineageKind.COARSENED_INTO)
    dimension = source.mesh.topological_dimension
    entities = EntityLineage(
        dimension,
        source.mesh.entity_set(dimension).entity_set_id,
        target.mesh.entity_set(dimension).entity_set_id,
        source_ids,
        target_ids,
        kinds,
    )
    return MeshLineage(source.mesh.topology_id, target.mesh.topology_id, (entities,))


def _require_hp_source_binding(
    source: CellMeshingResult, epoch: FiniteElementHPEpoch, /
) -> None:
    """Bind the forest's current physical charts to the actual source geometry."""
    mesh, topology = source.mesh, epoch.topology
    if not np.array_equal(mesh.coordinates, epoch.mesh.coordinates):
        raise ValueError("The hp epoch coordinates differ from the source mesh.")
    if (
        epoch.geometry.topology_id != topology.topology_id
        or epoch.geometry.cell_kind != topology.cell_kind
        or epoch.geometry.capacity != topology.capacity
        or epoch.geometry.dimension != topology.dimension
        or not np.array_equal(epoch.geometry.allocated, topology.allocated)
    ):
        raise ValueError("The hp forest geometry belongs to a different topology.")
    if not _piecewise_linear_geometry(mesh, source.geometry):
        raise ValueError(
            "HP adaptation requires the source's exact multilinear geometry."
        )
    active = np.asarray(topology.active, dtype=np.bool_)
    slots = {
        int(identifier): slot
        for slot, identifier in enumerate(np.asarray(topology.cell_global_ids))
        if active[slot]
    }
    points = np.asarray(mesh.coordinates)
    forest_vertices = np.asarray(epoch.geometry.cell_vertices)
    seen: set[int] = set()
    for block in mesh.blocks:
        if block.cell_kind != topology.cell_kind or not np.all(block.vertex_valid):
            raise ValueError("The hp source has incompatible cell blocks.")
        identifiers = [int(value) for value in np.asarray(block.global_ids)]
        if len(set(identifiers)) != len(identifiers) or any(
            identifier not in slots or identifier in seen for identifier in identifiers
        ):
            raise ValueError("The hp forest and source active cell IDs disagree.")
        seen.update(identifiers)
        block_slots = [slots[identifier] for identifier in identifiers]
        if not np.array_equal(
            points[np.asarray(block.vertices, dtype=np.int64)],
            forest_vertices[block_slots],
        ):
            raise ValueError("The hp forest geometry differs from the source mesh.")
    if seen != set(slots):
        raise ValueError("The hp forest and source active cell IDs disagree.")


def _require_hp_protected_scopes(
    source: CellMesh, target: CellMesh, scopes: tuple[MeshingScope, ...], /
) -> None:
    """Refuse an edit if any protected entity or its exact vertices disappear."""
    for scope in scopes:
        dimension = scope.entity_dimension
        source_rows = _selected_rows(source, scope)
        target_ids = {
            int(identifier): row
            for row, identifier in enumerate(
                np.asarray(target.entity_set(dimension).entity_ids, dtype=np.int64)
            )
        }
        source_ids = np.asarray(source.entity_set(dimension).entity_ids, dtype=np.int64)
        for row in source_rows:
            identifier = int(source_ids[row])
            if identifier not in target_ids:
                raise ValueError("HP adaptation would remove a protected entity.")
            target_row = target_ids[identifier]
            source_vertices = _closure_rows(
                source, dimension, np.asarray([row], dtype=np.int64), 0
            )
            target_vertices = _closure_rows(
                target, dimension, np.asarray([target_row], dtype=np.int64), 0
            )
            source_points = sorted(
                tuple(point) for point in np.asarray(source.coordinates)[source_vertices]
            )
            target_points = sorted(
                tuple(point) for point in np.asarray(target.coordinates)[target_vertices]
            )
            if source_points != target_points:
                raise ValueError("HP adaptation would alter a protected entity.")


def _complete_hp_parents(epoch: FiniteElementHPEpoch, marked: np.ndarray, /) -> Any:
    """Parents whose complete active leaf family is marked for coarsening."""

    topology = epoch.topology
    identifiers = np.asarray(topology.cell_global_ids, dtype=np.int64)
    active = np.asarray(topology.active, dtype=np.bool_)
    children = np.asarray(topology.child_slots, dtype=np.int64)
    child_valid = np.asarray(topology.child_valid, dtype=np.bool_)
    safe = np.where(child_valid, children, 0)
    leaf = ~np.any(child_valid[safe], axis=2)
    family = (
        np.asarray(topology.allocated, dtype=np.bool_)
        & ~active
        & (np.count_nonzero(child_valid, axis=1) == topology.child_capacity)
        & np.all(~child_valid | (active[safe] & leaf), axis=1)
    )
    chosen = family & np.all(~child_valid | np.isin(identifiers[safe], marked), axis=1)
    return identifiers[chosen]


def _prepare_hp_adaptation_epoch(
    source_epoch: FiniteElementHPEpoch,
    refinement: FiniteElementHPRefinementResult,
    prepared_id: str,
    source_mesh: CellMesh,
    protected_scopes: tuple[MeshingScope, ...],
    /,
) -> FiniteElementHPEpoch:
    """Derive the canonical target mesh and fields from replayable HP inputs."""
    from ..discretization.fem._hp_runtime import _prepare_hp_transition_epoch

    mesh, _, _ = hp_active_cell_mesh(
        refinement.topology,
        refinement.geometry,
        numeric_version=f"adaptation:{prepared_id}",
    )
    mesh = canonicalize_cell_mesh(mesh)
    _require_hp_protected_scopes(source_mesh, mesh, protected_scopes)
    epoch = _prepare_hp_transition_epoch(
        source_epoch, refinement.topology, refinement.geometry, refinement.lineage, mesh
    )
    canonical = canonicalize_cell_mesh(epoch.mesh)
    if canonical is not epoch.mesh:
        epoch = _prepare_hp_transition_epoch(
            source_epoch,
            refinement.topology,
            refinement.geometry,
            refinement.lineage,
            canonical,
        )
    _require_hp_protected_scopes(source_mesh, epoch.mesh, protected_scopes)
    return epoch


def _execute_hp_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
        request.hierarchy, FiniteElementHPEpoch
    ):
        raise TypeError("HP execution requires its source-bound marked request.")
    epoch = request.hierarchy
    source = prepared.source
    refine = np.asarray(request.refine_cell_ids, dtype=np.int64)
    coarsen = np.asarray(request.coarsen_cell_ids, dtype=np.int64)
    if refine.size:
        closed, _ = balanced_hp_refinement_ids(epoch.topology, epoch.interfaces, refine)
        result = refine_tensor_hp_cells(
            epoch.topology,
            epoch.geometry,
            np.asarray(closed, dtype=np.int64),
        )
        kind = MeshTransitionKind.REFINE
        partial = False
    else:
        parents = _complete_hp_parents(epoch, coarsen)
        if parents.size == 0:
            return _unchanged(
                prepared,
                HPAdaptationEvidence(request, None, prepared.policy.protected_scopes),
                epoch,
                status=(
                    MeshAdaptationStatus.PARTIAL
                    if coarsen.size
                    else MeshAdaptationStatus.UNCHANGED
                ),
            )
        result = coarsen_tensor_hp_cells(epoch.topology, epoch.geometry, parents)
        kind = MeshTransitionKind.COARSEN
        covered = np.asarray(result.lineage.source_slots)[
            np.asarray(result.lineage.relation_mask("coarsening"), dtype=np.bool_)
        ]
        partial = covered.size != coarsen.size
    target_epoch = _prepare_hp_adaptation_epoch(
        epoch, result, prepared.prepared_id, source.mesh, prepared.policy.protected_scopes
    )
    mesh = target_epoch.mesh
    if source.attributes:
        raise ValueError(
            "The hp route has no exact attribute transfer for retained mesh scopes."
        )
    target_geometry = CellGeometrySpec.affine(mesh)
    # The transition epoch carries rebuilt concrete fields and trace constraints.
    lineage = project_hp_lineage(epoch, target_epoch, result.lineage)
    material_requested = prepared.material_reference is not None or (
        prepared.prior_transition is not None
        and (
            prepared.prior_transition.volume_material_chain is not None
            or prepared.prior_transition.material_reference is not None
        )
    )
    hp_reference_maps = (
        _identity_reference_maps_for_transition(source.mesh, mesh)
        if material_requested or source.layer_curving_evidence is not None
        else ()
    )
    hp_geometry_transition = (
        _transition_geometry_record(
            source, mesh, target_geometry, reference_maps=hp_reference_maps
        )
        if hp_reference_maps
        else None
    )
    layer_curving_evidence = None
    if source.layer_curving_evidence is not None:
        target_chart_witness = _retarget_source_boundary_chart_witness(
            source,
            mesh,
            target_geometry,
            lineage,
            source.layer_curving_evidence.chart_witness,
            reference_maps=hp_reference_maps,
        )
        from ._layer_curving import renew_layer_curving_source_evidence

        layer_curving_evidence = renew_layer_curving_source_evidence(
            source.layer_curving_evidence,
            source.mesh,
            source.geometry,
            mesh,
            target_geometry,
            target_chart_witness,
            lineage,
            hp_reference_maps,
        )
    renewed_inputs = _renew_transition_certification_inputs(
        source,
        mesh,
        target_geometry,
        lineage,
        reference_maps=hp_reference_maps,
        transition=hp_geometry_transition,
    )
    certification_inputs, validated_witnesses, cad_tables = (
        (None, (), ()) if renewed_inputs is None else renewed_inputs
    )
    patches, zones, labels, boundaries = _inherited_organization(source, mesh, lineage)
    association_transfer = prepared.policy.association_transfer
    if source.associations and association_transfer is None:
        raise ValueError(
            "The hp route needs an exact transfer for retained source associations."
        )
    associations = (
        cad_tables
        if cad_tables
        and type(association_transfer) is BRepAssociationTransfer
        and association_transfer.source_namespaces[0]
        == (cad_tables[0].source_id, cad_tables[0].source_revision)
        else association_transfer.propagate(
            source,
            lineage,
            mesh,
            vertex_stencil=None,
            geometry_transition=hp_geometry_transition,
            target_fidelity_witness=(
                certification_inputs.fidelity_witness
                if certification_inputs is not None
                and isinstance(
                    certification_inputs.fidelity_witness,
                    (SourceBoundaryChartWitness, SourceBoundaryFaceImageWitness),
                )
                else None
            ),
            target_scoped_fidelity=(
                ()
                if certification_inputs is None
                else certification_inputs.scoped_fidelity
            ),
            validated_fidelity=validated_witnesses,
        )
        if association_transfer is not None and source.associations
        else ()
    )
    target = certify_cell_mesh(
        mesh,
        source.coordinate_contract,
        geometry=target_geometry,
        audit_policy=_acceptance_audit_policy(
            prepared.policy.audit_policy, certification_inputs
        ),
        certification_inputs=certification_inputs,
        validated_witnesses=validated_witnesses,
        fidelity_premise=_fidelity_premise(
            source, certification_inputs, hp_geometry_transition
        ),
        patches=patches,
        zones=zones,
        labels=labels,
        associations=associations,
        surface_source=source.surface_source,
        region_boundary_evidence=boundaries,
        planar_embedding=source.planar_embedding,
        layer_curving_evidence=layer_curving_evidence,
        validity_parent=None if certification_inputs is None else source.audit.validity,
    )
    if target.mesh.topology_id != mesh.topology_id:
        raise ValueError("Certification reordered the hp target topology.")
    material_chain = _extend_prior_volume_material_chain(
        prepared.prior_transition,
        source,
        target,
        lineage,
        material_reference=prepared.material_reference,
        reference_maps=hp_reference_maps,
        coordinate_transition=hp_geometry_transition,
    )
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        kind,
        geometry_transition=hp_geometry_transition,
        volume_material_chain=material_chain,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        target,
        transition,
        lineage,
        None,
        None,
        None,
        HPAdaptationEvidence(request, result, prepared.policy.protected_scopes),
        target_epoch,
    )


def _compliance(
    prepared: PreparedMeshAdaptation | _StoredAdaptationBinding,
    target: CellMeshingResult,
    /,
) -> MeshingComplianceReport:
    """Bind the route's scientific findings to the adaptation request."""
    return MeshingComplianceReport(
        f"mesh-adaptation:{prepared.prepared_id}",
        issues=target.compliance.issues,
        requested=target.compliance.requested,
        achieved=target.compliance.achieved,
    )


def _adaptation_result(
    prepared: PreparedMeshAdaptation, outcome: _RouteOutcome, started: float, /
) -> MeshAdaptationResult:
    """Carry the distribution through the lineage, measure compliance, and bind."""

    policy = prepared.policy
    distribution = None
    if policy.distribution is not None and outcome.transition is not None:
        distribution = prepare_distribution_transition(
            policy.distribution,
            MeshPart(policy.distribution.part.name, outcome.target),
            # ty: ignore[invalid-argument-type]
            outcome.lineage,
            # ty: ignore[invalid-argument-type]
            policy=policy.partition_policy,
        )
    elapsed = time.monotonic() - started
    return MeshAdaptationResult(
        prepared,
        outcome,
        _compliance(prepared, outcome.target),
        distribution,
        elapsed,
    )


def execute_mesh_adaptation(prepared: PreparedMeshAdaptation, /) -> MeshAdaptationResult:
    """Execute exactly the prepared route and certify its target."""

    if not isinstance(prepared, PreparedMeshAdaptation):
        raise TypeError("prepared must be PreparedMeshAdaptation.")
    started = time.monotonic()
    match prepared.policy.route:
        case MeshAdaptationRoute.NATIVE_BISECTION:
            outcome = _execute_bisection_route(prepared)
        case MeshAdaptationRoute.NATIVE_MIXED:
            outcome = _execute_mixed_route(prepared)
        case MeshAdaptationRoute.NATIVE_POLYHEDRAL:
            outcome = _execute_polyhedral_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_2D:
            outcome = _execute_metric_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_SURFACE:
            outcome = _execute_surface_metric_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_3D:
            outcome = _execute_tetra_metric_route(prepared)
        case MeshAdaptationRoute.DEVICE_BISECTION:
            # Lazy: the device epoch module builds on this module's result types.
            from ._device_adaptation import _execute_device_bisection_route

            outcome = _execute_device_bisection_route(prepared)
        case MeshAdaptationRoute.DEVICE_METRIC_2D:
            from ._device_metric import _execute_device_metric_route

            outcome = _execute_device_metric_route(prepared)
        case MeshAdaptationRoute.MMG:
            outcome = _execute_mmg_route(prepared)
        case MeshAdaptationRoute.OMEGA_H:
            outcome = _execute_omega_h_route(prepared)
        case MeshAdaptationRoute.HP:
            outcome = _execute_hp_route(prepared)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")
    return _adaptation_result(prepared, outcome, started)


__all__ = [
    "MarkedMeshAdaptation",
    "MeshAdaptationPolicy",
    "MeshAdaptationResult",
    "MeshAdaptationRoute",
    "MeshAdaptationStatus",
    "MetricMeshAdaptation",
    "PreparedMeshAdaptation",
    "RelocationMeshAdaptation",
    "execute_mesh_adaptation",
    "prepare_mesh_adaptation",
    "project_hp_lineage",
    "_extend_prior_volume_material_chain",
    "_identity_lineage",
    "_identity_reference_maps_for_transition",
    "_inherited_organization",
    "_inherited_scope",
    "_piecewise_linear_geometry",
    "_renew_transition_certification_inputs",
    "_retarget_source_boundary_chart_witness",
    "_transition_geometry_record",
]
