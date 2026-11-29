#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Core contracts, enums, requests, policies, evidence, and result records."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from enum import StrEnum
from fractions import Fraction
from functools import cached_property
from typing import (
    Any,
    final,
    NamedTuple,
)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

from ..._fingerprint import (
    array_tree_fingerprint,
    canonical_fingerprint,
)
from ..._geometry_predicates import PredicateMode
from ..._model._structure import FiniteElementHPEpochArchiveRecipe
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization import CellMesh
from ...discretization._adaptive_simplex import AdaptiveSimplexPolicy
from ...discretization._cell_geometry_transition_types import CellGeometryTransition
from ...discretization._surface_chart_records import SurfaceChartWitness
from ...discretization.fem import (
    FiniteElementHPEpoch,
    FiniteElementHPRefinementResult,
    FiniteElementTopologyTransfer,
)
from ...discretization.finite_volume._unstructured_remap import (
    UnstructuredConservativeRemapPlan,
)
from ...geometry._source_boundary_records import SourceBoundaryChartWitness
from ...geometry._source_fidelity_certificate import SourceFidelityWitness
from ...geometry._volume_material_deformation import MaterialReferenceDeclaration
from ...typing import checked
from .._association import (
    AssociationTransfer,
    BRepAssociationTransfer,
)
from .._association_composition import ComposedAssociationTransfer
from .._audit import CellMeshAuditPolicy
from .._bisection import (
    BisectionCompatibility,
    BisectionEvidence,
    BisectionHierarchy,
)
from .._device_metric import DeviceMetricEvidence
from .._distribution import (
    MeshDistribution,
    MeshDistributionTransition,
    MeshPartitionPolicy,
)
from .._implicit_association_transfer import ImplicitAssociationTransfer
from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
from .._layer_core_root_geometry import ComputedLayerCoreRoot
from .._lineage import (
    CellMeshTransition,
    EntityLineageKind,
    MeshLineage,
    VertexInterpolationStencil,
)
from .._local_metric import LocalMetricEvidence
from .._mapped_reference_association import MappedReferenceAssociationTransfer
from .._metric import MeshMetricField
from .._mixed_adaptation import (
    MixedAdaptationEvidence,
    MixedAdaptationHierarchy,
    MixedCellContentTransfer,
    MixedLayerColumns,
)
from .._periodic import PeriodicRefinementEdgeLock
from .._plc_association_transfer import PlcAssociationTransfer
from .._polyhedral_adaptation import (
    PolyhedralAdaptationEvidence,
    PolyhedralAdaptationHierarchy,
    PolyhedralAdaptationRequest,
)
from .._result import (
    CellMeshingResult,
    MeshingComplianceReport,
)
from .._scope import MeshingScope
from .._surface_association_transfer import SurfaceAssociationTransfer
from .._surface_metric import SurfaceMetricOutcome
from .._tetra_metric import TetraMetricEvidence
from ..providers._mmg import (
    MmgAdaptationResult,
    MmgOptions,
    MmgProvider,
)
from ..providers._omega_h import (
    OmegaHAdaptationResult,
    OmegaHOptions,
    OmegaHProvider,
)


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


type MeshAdaptationRequest = (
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


def _cell_ids(mesh: CellMesh, /) -> np.ndarray:
    return np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks]
    )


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
            from ._prepare import _validate_material_reference_seed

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


@final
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
        from .._model_codec import _hp_epoch_archive_recipe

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


type MeshAdaptationEvidence = (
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
        from .._adaptation_restore import (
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


class _NativeTarget(NamedTuple):
    target: CellMeshingResult
    transition: CellMeshTransition
    lineage: MeshLineage
    stencil: VertexInterpolationStencil
    transfer: FiniteElementTopologyTransfer | None
    surface_chart_witness: SurfaceChartWitness | SourceBoundaryChartWitness | None = None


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


# Preserve canonical package identity for archive codecs, telemetry filtering,
# and scientific type IDs (`phydrax._identity._type_id`).
for _exported_type in (
    MeshAdaptationStatus,
    MeshAdaptationRoute,
    MarkedMeshAdaptation,
    MetricMeshAdaptation,
    RelocationMeshAdaptation,
    MeshAdaptationPolicy,
    _AdaptationConstraints,
    PreparedMeshAdaptation,
    HPAdaptationEvidence,
    _StoredAdaptationBinding,
    MeshAdaptationResult,
    _RouteOutcome,
    _NativeTarget,
    _ExactSourceVertices2D,
):
    _exported_type.__module__ = "phydrax.meshing._adaptation"
del _exported_type
