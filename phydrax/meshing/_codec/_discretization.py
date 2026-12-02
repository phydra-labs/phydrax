#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Discretization, FE/HP, linalg, sparse, material, and composition codec handlers."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping
from typing import Any, NoReturn

from ..._model._archive_io import _same_model_content, _same_restore_content
from ..._model._archive_registry import (
    _register_artifact_types,
    RestoreContext,
    TypeRegistrar,
)
from ..._model._structure import (
    DistributedFiniteElementTransferArchiveRecipe,
    FiniteElementAcceptedStateArchiveRecipe,
    FiniteElementFieldBanksArchiveRecipe,
    FiniteElementHPEpochArchiveRecipe,
    FiniteVolumeOversetPartSpecArchiveRecipe,
    FiniteVolumeOversetPolicyArchiveRecipe,
    FiniteVolumeOwnerLocalCellStateBankArchiveRecipe,
    FiniteVolumeOwnerLocalRepartitionContextArchiveRecipe,
    FiniteVolumeRuntimeStateArchiveRecipe,
    model_structure_recipe,
    PERIODIC_FINITE_ELEMENT_TRANSFER_ROOT_ENTRY_IDS,
    PeriodicFiniteElementTransferArchiveRecipe,
    SparseCoordinateOperatorArchiveRecipe,
)


def _hp_epoch_archive_recipe(value: Any, /) -> FiniteElementHPEpochArchiveRecipe:
    """Capture an epoch's concrete prepared field layouts, not their callbacks."""
    import numpy as np

    from ...discretization.fem._hp_runtime import FiniteElementHPTraceConstraintPlan

    fields = None
    if value.discretization is not None:
        topology = value.topology
        layouts = []
        for field, dofs, elements in zip(
            value.discretization.field_spaces,
            value.discretization.dof_maps,
            value.discretization.elements,
            strict=True,
        ):
            continuity = {element.continuity for element in elements}
            if continuity not in ({"conforming"}, {"discontinuous"}):
                raise ValueError("hp field has unsupported element continuity.")
            conformity = "L2" if continuity == {"discontinuous"} else "H1"
            degrees = tuple(
                tuple(
                    int(np.unique(np.asarray(element.reference_nodes)[:, axis]).size - 1)
                    for axis in range(topology.dimension)
                )
                for element in elements
            )
            layouts.append(
                (
                    field.name,
                    conformity,
                    dofs.component_shape,
                    degrees,
                    tuple(x.element_id for x in elements),
                )
            )
        fields = tuple(layouts)
    if any(
        type(plan) is not FiniteElementHPTraceConstraintPlan
        for _, plan in value.constraints
    ):
        raise TypeError("hp epoch contains an unsupported trace constraint.")
    return FiniteElementHPEpochArchiveRecipe(
        value.mesh,
        value.topology,
        value.geometry,
        fields,
        value.epoch_id,
        value.worksets.plan_id,
        value.interfaces.plan_id,
        None if value.discretization is None else value.discretization.prepared_id,
        tuple((name, plan.plan_id) for name, plan in value.constraints),
    )


def _restore_hp_epoch_archive_recipe(
    item: FiniteElementHPEpochArchiveRecipe, restore: Callable[[Any], Any], /
) -> Any:
    import numpy as np

    from ...discretization.fem._generic import FiniteElementFieldSpec, FiniteElementPlan
    from ...discretization.fem._high_order import ReferenceNodalFamily
    from ...discretization.fem._hp_runtime import (
        _hp_trace_constraint_for_field,
        certify_finite_element_hp_geometry,
        finite_element_hp_interface_plan,
        FiniteElementHPEpoch,
        FiniteElementHPGeometry,
        FiniteElementHPTraceConstraintPlan,
    )
    from ...discretization.fem._reference import FiniteElementSpec

    topology = restore(item.topology)
    stored_geometry = item.geometry
    if type(stored_geometry) is not FiniteElementHPGeometry:
        raise TypeError("hp epoch requires its canonical geometry owner.")
    geometry = FiniteElementHPGeometry(
        topology,
        stored_geometry.cell_vertices,
        stored_geometry.reference_lower,
        stored_geometry.reference_upper,
    )
    if not _same_model_content(geometry, stored_geometry):
        raise ValueError("Stored hp geometry differs from its constructor.")
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    if not certify_finite_element_hp_geometry(topology, geometry, interfaces).passed:
        raise ValueError("Stored hp geometry failed its certificate.")
    mesh = restore(item.mesh)
    slots = {
        int(identifier): slot
        for slot, identifier in enumerate(np.asarray(topology.cell_global_ids))
        if bool(np.asarray(topology.active)[slot])
    }
    for block in mesh.blocks:
        if block.cell_kind != topology.cell_kind or not np.all(block.vertex_valid):
            raise ValueError("Stored hp mesh has an incompatible cell block.")
        try:
            block_slots = [slots[int(identifier)] for identifier in block.global_ids]
        except KeyError as error:
            raise ValueError("Stored hp mesh names an unknown active cell.") from error
        if not np.array_equal(
            np.asarray(mesh.coordinates)[np.asarray(block.vertices)],
            np.asarray(geometry.cell_vertices)[block_slots],
        ):
            raise ValueError("Stored hp mesh differs from its forest geometry.")
    if item.fields is None:
        epoch = FiniteElementHPEpoch(mesh, topology, geometry, interfaces)
    else:
        specs = []
        for name, conformity, components, degrees, identifiers in item.fields:
            if conformity not in ("H1", "L2") or len(degrees) != len(mesh.blocks):
                raise ValueError("Stored hp field layout is invalid.")
            elements = {}
            for block, degree, identifier in zip(
                mesh.blocks, degrees, identifiers, strict=True
            ):
                element = ReferenceNodalFamily(
                    topology.cell_kind, degree
                ).finite_element()
                if conformity == "L2":
                    entities: list[tuple[tuple[int, ...], ...]] = [
                        tuple(() for _ in level) for level in element.entity_dofs
                    ]
                    entities[-1] = (tuple(range(element.local_dof_count)),)
                    element = FiniteElementSpec(
                        "DiscontinuousTensorProductLagrange",
                        element.cell_kind,
                        element.degree,
                        element.reference_nodes,
                        tuple(entities),
                        value_spec=element.value_spec,
                        continuity="discontinuous",
                        representation=element.representation,
                        tabulator=element.tabulate,
                        tabulator_id=f"discontinuous:{element.element_id}",
                    )
                if element.element_id != identifier:
                    raise ValueError("Stored hp field element identity changed.")
                elements[block.name] = element
            specs.append(
                FiniteElementFieldSpec(name, elements, component_shape=components)
            )
        discretization = FiniteElementPlan(mesh, tuple(specs)).prepare()
        slots_by_id = {
            int(identifier): slot
            for slot, identifier in enumerate(np.asarray(topology.cell_global_ids))
            if bool(np.asarray(topology.active)[slot])
        }
        active_slots = np.asarray(
            [
                slots_by_id[int(identifier)]
                for block in mesh.blocks
                for identifier in block.global_ids
            ],
            dtype=np.int32,
        )
        constraints = tuple(
            (
                name,
                _hp_trace_constraint_for_field(
                    topology, interfaces, discretization, active_slots, index
                ),
            )
            for index, (name, conformity, _, _, _) in enumerate(item.fields)
            if conformity == "H1"
        )
        if any(
            type(plan) is not FiniteElementHPTraceConstraintPlan
            for _, plan in constraints
        ):
            raise TypeError("hp trace preparation returned an unsupported owner.")
        epoch = FiniteElementHPEpoch(
            mesh,
            topology,
            geometry,
            interfaces,
            discretization=discretization,
            constraints=constraints,
        )
    constraint_ids: list[tuple[str, str]] = []
    for name, plan in epoch.constraints:
        if (
            not isinstance(plan, FiniteElementHPTraceConstraintPlan)
            or type(plan) is not FiniteElementHPTraceConstraintPlan
        ):
            raise TypeError("hp trace preparation returned an unsupported owner.")
        constraint_ids.append((name, plan.plan_id))
    if (
        epoch.epoch_id != item.epoch_id
        or epoch.worksets.plan_id != item.workset_id
        or epoch.interfaces.plan_id != item.interface_id
        or (None if epoch.discretization is None else epoch.discretization.prepared_id)
        != item.prepared_id
        or tuple(constraint_ids) != item.constraint_ids
    ):
        raise ValueError("Stored hp epoch identity differs from canonical preparation.")
    return epoch


def _restore_owner_local_dependencies(
    value: Any, restore: Callable[[Any], Any], /
) -> Any:
    """Rebuild executable dependencies before the owner replays geometry."""
    import jax

    from ..._model._structure import _FiniteElementSpecArchiveProjection
    from ...linalg._operator_pairing import OperatorPairingArchiveRecipe
    from ...linalg._spaces import ArraySpaceArchiveRecipe
    from .._distribution_forest import PeriodicSimplexForest

    recipe_types = (
        ArraySpaceArchiveRecipe,
        _FiniteElementSpecArchiveProjection,
        OperatorPairingArchiveRecipe,
        SparseCoordinateOperatorArchiveRecipe,
        PeriodicSimplexForest,
    )
    return jax.tree_util.tree_map(
        lambda node: restore(node) if type(node) in recipe_types else node,
        value,
        is_leaf=lambda node: type(node) in recipe_types,
    )


def _validate_periodic_fe_transfer_bindings(
    composition: Any,
    mesh: Any,
    settings: tuple[Any, ...],
    periodic: Any,
    distributed: Any,
    /,
) -> None:
    from ..._fingerprint import canonical_fingerprint

    settings_id = canonical_fingerprint(
        {"kind": "periodic-finite-element-transfer-settings", "settings": settings}
    )
    entries = {entry.entry_id: entry for entry in composition.entries}
    mesh_entry = entries["mesh/periodic-topology"]
    settings_entry = entries["transfer/settings"]
    periodic_entry = entries["transfer/periodic"]
    distributed_entry = entries["transfer/distributed"]
    expected_entries = (
        (
            mesh_entry,
            "topology",
            "phydrax.discretization",
            mesh.topology_id,
            mesh.mesh_id,
            "periodic-finite-element-cover-mesh",
            frozenset(),
        ),
        (
            settings_entry,
            "model-parameter",
            "phydrax.discretization.fem",
            settings_id,
            settings_id,
            "periodic-finite-element-transfer-settings",
            frozenset({mesh_entry.binding("structure"), mesh_entry.binding("revision")}),
        ),
        (
            periodic_entry,
            "transfer",
            "phydrax.discretization.fem",
            periodic.complex_map.map_id,
            periodic.transfer_id,
            "periodic-finite-element-quotient-transfer",
            frozenset(
                {
                    mesh_entry.binding("structure"),
                    mesh_entry.binding("revision"),
                    settings_entry.binding("semantics"),
                }
            ),
        ),
        (
            distributed_entry,
            "transfer",
            "phydrax.discretization.fem",
            distributed.complex_map.map_id,
            distributed.transfer_id,
            "distributed-finite-element-quotient-transfer",
            frozenset(
                {
                    periodic_entry.binding("revision"),
                    settings_entry.binding("semantics"),
                }
            ),
        ),
    )
    for (
        entry,
        role,
        owner_id,
        structure_id,
        revision_id,
        semantics_id,
        dependencies,
    ) in expected_entries:
        if (
            entry.role,
            entry.owner_id,
            entry.structure_id,
            entry.revision_id,
            entry.semantics_id,
            frozenset(entry.dependencies),
        ) != (
            role,
            owner_id,
            structure_id,
            revision_id,
            semantics_id,
            dependencies,
        ):
            raise ValueError("Periodic FE source-context bindings changed.")
    if composition.boundary_id != "periodic-distributed-fe-transfer:archive":
        raise ValueError("Periodic FE source-context bindings changed.")


def _restore_periodic_finite_element_transfer_root(
    item: Any, restore: Callable[[Any], Any], /
) -> Any:
    """Rebuild a periodic FE transfer root from its mesh, settings and owner rows.

    The archive keeps only these authoritative inputs plus the transfer
    identities; every quotient operator, its evidence and the distributed
    sparse plans are recomputed here and must reproduce the stored identities.
    """
    from ...discretization._cell_mesh import CellMesh
    from ...discretization.fem._de_rham import FiniteElementDeRhamComplex
    from ...lifecycle._composition_rebind import Composition, CompositionEntry

    stored = {entry.entry_id: entry for entry in item.entries}
    mesh = restore(stored["mesh/periodic-topology"].value)
    settings = restore(stored["transfer/settings"].value)
    periodic_recipe = stored["transfer/periodic"].value
    distributed_recipe = stored["transfer/distributed"].value
    if (
        type(mesh) is not CellMesh
        or not isinstance(settings, tuple)
        or len(settings) != 6
    ):
        raise TypeError(
            "Periodic FE archive lacks its exact source mesh/settings context."
        )
    if (
        type(periodic_recipe) is not PeriodicFiniteElementTransferArchiveRecipe
        or type(distributed_recipe) is not DistributedFiniteElementTransferArchiveRecipe
    ):
        raise TypeError("Periodic FE archive transfers must be stored by identity.")
    source_family, source_order, target_family, target_order, boundary, part_count = (
        settings
    )
    if (
        not isinstance(source_family, str)
        or type(source_order) is not int
        or not isinstance(target_family, str)
        or type(target_order) is not int
        or boundary not in ("absolute", "relative")
        or type(part_count) is not int
        or part_count <= 0
    ):
        raise TypeError("Periodic FE archive settings are malformed.")
    source_complex = FiniteElementDeRhamComplex(
        mesh,
        family=source_family,
        order=source_order,
    )
    target_complex = FiniteElementDeRhamComplex(
        mesh,
        family=target_family,
        order=target_order,
    )
    periodic = source_complex.transfer_periodic_quotient(
        target_complex,
        boundary=boundary,
    )
    if (
        periodic.transfer_id,
        periodic.complex_map.map_id,
        periodic.lifted_transfer_result.evidence_id,
        periodic.quotient_transfer_result.evidence_id,
    ) != tuple(periodic_recipe):
        raise ValueError("Periodic FE evidence differs from its current mesh/settings.")
    distributed = periodic.distributed(
        distributed_recipe.source_owners,
        distributed_recipe.target_owners,
        part_count,
    )
    if distributed.transfer_id != distributed_recipe.transfer_id:
        raise ValueError("Distributed FE evidence differs from its current owner rows.")
    rebuilt = {
        "mesh/periodic-topology": mesh,
        "transfer/settings": settings,
        "transfer/periodic": periodic,
        "transfer/distributed": distributed,
    }
    composition = Composition(
        tuple(
            CompositionEntry(
                rebuilt[entry.entry_id],
                entry_id=entry.entry_id,
                role=entry.role,
                owner_id=entry.owner_id,
                structure_id=entry.structure_id,
                revision_id=entry.revision_id,
                semantics_id=entry.semantics_id,
                dependencies=tuple(restore(value) for value in entry.dependencies),
            )
            for entry in item.entries
        ),
        boundary_id=item.boundary_id,
    )
    if composition.composition_id != item.composition_id:
        raise ValueError("Periodic FE archive changed its composition identity.")
    _validate_periodic_fe_transfer_bindings(
        composition, mesh, settings, periodic, distributed
    )
    return composition


def finite_element_field_banks_recipe(
    space: Any, layouts: tuple[Any, ...], fields: tuple[Any, ...], /
) -> FiniteElementFieldBanksArchiveRecipe:
    """Capture typed field coefficients against an already prepared FE space."""
    from ...solver._finite_element_schedule import FiniteElementAcceptedFieldLayout

    if any(type(layout) is not FiniteElementAcceptedFieldLayout for layout in layouts):
        raise TypeError("Field banks require canonical accepted FE layouts.")
    recipe = FiniteElementFieldBanksArchiveRecipe(
        tuple(layout.recipe() for layout in layouts),
        tuple(fields),
        space.mesh.topology_id,
        space.prepared_id,
    )
    restore_finite_element_field_banks(recipe, space)
    return recipe


def restore_finite_element_field_banks(
    recipe: FiniteElementFieldBanksArchiveRecipe, space: Any, /
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Bind stored field layouts and coefficients to an independently prepared space."""
    import numpy as np

    from ...discretization.fem._generic import FiniteElementDiscretization
    from ...solver._finite_element_schedule import (
        FiniteElementAcceptedFieldLayout,
        FiniteElementAcceptedFieldLayoutRecipe,
    )

    if (
        type(recipe) is not FiniteElementFieldBanksArchiveRecipe
        or type(space) is not FiniteElementDiscretization
    ):
        raise TypeError("Field-bank restore needs its canonical recipe and FE space.")
    if (
        recipe.topology_id != space.mesh.topology_id
        or recipe.prepared_id != space.prepared_id
    ):
        raise ValueError("Stored field banks do not bind the current FE space.")
    layout_values = []
    for item in recipe.field_layouts:
        if type(item) is not FiniteElementAcceptedFieldLayoutRecipe:
            raise TypeError("Stored FE field layouts have the wrong owner.")
        layout_values.append(FiniteElementAcceptedFieldLayout.from_recipe(item))
    layouts = tuple(layout_values)
    if len(layouts) != len(space.dof_maps) or len(recipe.fields) != len(layouts):
        raise ValueError("Stored FE fields and prepared layout counts differ.")
    for layout, field, field_space, dofs, elements in zip(
        layouts,
        recipe.fields,
        space.field_spaces,
        space.dof_maps,
        space.elements,
        strict=True,
    ):
        if (
            layout.name != field_space.name
            or layout.storage_kind != "canonical_dofs"
            or layout.periodic_quotient
        ):
            raise ValueError("Stored FE field name or storage does not bind the layout.")
        expected = layout.field_spec.resolve(space.mesh)
        if tuple(element.element_id for element in expected) != tuple(
            element.element_id for element in elements
        ):
            raise ValueError(
                "Stored FE reference elements differ from the prepared space."
            )
        if np.asarray(field).shape != (dofs.global_dof_count, *layout.component_shape):
            raise ValueError("Stored FE coefficient shape differs from its DOF layout.")
    return layouts, recipe.fields


def _rebuild_policy(policy: Any, restore: RestoreContext, /) -> Any:
    import numpy as np

    from ...linalg._preconditioning import PreconditioningPolicy

    if policy is None or isinstance(policy, (bool, int, float, str, bytes, np.dtype)):
        return policy
    if isinstance(policy, tuple):
        items = tuple(_rebuild_policy(item, restore) for item in policy)
        return type(policy)(*items) if "_fields" in vars(type(policy)) else items
    if isinstance(policy, list):
        return [_rebuild_policy(item, restore) for item in policy]
    if isinstance(policy, Mapping):
        return {
            _rebuild_policy(key, restore): _rebuild_policy(item, restore)
            for key, item in policy.items()
        }
    if type(policy) is PreconditioningPolicy:
        if policy.preconditioner is not None:
            source = restore(policy.preconditioner)
        else:
            source = _rebuild_policy(policy.builder, restore)
        setup_operator = restore(policy.setup_operator)
        return PreconditioningPolicy(
            source,
            setup_operator=setup_operator,
            side=policy.side,
            refresh=policy.refresh_policy,
        )
    if dataclasses.is_dataclass(policy) and not isinstance(policy, type):
        cls = type(policy)
        stored_fields = {
            field.name: _rebuild_policy(
                object.__getattribute__(policy, field.name), restore
            )
            for field in dataclasses.fields(policy)
        }
        signature = inspect.signature(cls.__init__)
        positional: list[Any] = []
        keywords: dict[str, Any] = {}
        for parameter in tuple(signature.parameters.values())[1:]:
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if parameter.name not in stored_fields:
                if parameter.default is inspect.Parameter.empty:
                    raise TypeError(
                        f"Policy constructor {cls.__qualname__} has an "
                        f"unbound required parameter {parameter.name!r}."
                    )
                continue
            item = stored_fields[parameter.name]
            if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                positional.append(item)
            else:
                keywords[parameter.name] = item
        rebuilt = cls(*positional, **keywords)
        if model_structure_recipe(rebuilt) != model_structure_recipe(policy):
            raise ValueError(
                f"Stored {cls.__qualname__} fields differ from its constructor."
            )
        return rebuilt
    return policy


def _restore_material_site_id(item: Any, _restore: RestoreContext, /) -> Any:
    from ...equations._finite_element_material import MaterialSiteId

    site = MaterialSiteId(
        item.key,
        domain_id=item.domain_id,
        cell_id=item.cell_id,
        quadrature_rule_id=item.quadrature_rule_id,
        reference_site_id=item.reference_site_id,
    )
    if site.site_id != item.site_id:
        raise ValueError("Stored material site identity does not reproduce.")
    return site


def _restore_material_site_ownership(item: Any, restore: RestoreContext, /) -> Any:
    from ...equations._finite_element_material import MaterialSiteOwnership

    if len(item.site_ids) != len(item.owners):
        raise ValueError("Stored material ownership rows differ in length.")
    ownership = MaterialSiteOwnership(
        tuple(
            (restore(site), owner)
            for site, owner in zip(item.site_ids, item.owners, strict=True)
        ),
        part_count=item.part_count,
    )
    if (
        ownership.ownership_id != item.ownership_id
        or tuple(site.key for site in ownership.site_ids)
        != tuple(site.key for site in item.site_ids)
        or ownership.owners != item.owners
    ):
        raise ValueError("Stored material ownership does not reproduce.")
    return ownership


def _restore_material_state(item: Any, restore: RestoreContext, /) -> Any:
    from ...equations._finite_element_material import MaterialState

    state = MaterialState(
        restore(item.site_id),
        item.model_id,
        item.committed,
        trial=item.trial,
        state_version=item.state_version,
    )
    if state.layout_id != item.layout_id or state.state_id != item.state_id:
        raise ValueError("Stored material state identity does not reproduce.")
    return state


def _restore_material_transaction(item: Any, restore: RestoreContext, /) -> Any:
    from ...equations._finite_element_material import MaterialTransaction

    transaction = MaterialTransaction(
        tuple(restore(state) for state in item.states),
        ownership=None if item.ownership is None else restore(item.ownership),
        owner_rank=item.owner_rank,
    )
    if (
        transaction.layout_id != item.layout_id
        or transaction.transaction_id != item.transaction_id
        or tuple(state.site_id.key for state in transaction.states)
        != tuple(state.site_id.key for state in item.states)
    ):
        raise ValueError("Stored material transaction identity does not reproduce.")
    return transaction


def _restore_material_checkpoint_payload(item: Any, restore: RestoreContext, /) -> Any:
    from ...equations._finite_element_material import MaterialCheckpointPayload

    payload = MaterialCheckpointPayload(restore(item.state), plan_id=item.plan_id)
    if payload.layout_id != item.layout_id or payload.payload_id != item.payload_id:
        raise ValueError("Stored material checkpoint payload does not reproduce.")
    return payload


def _restore_sparse_coordinate_operator_recipe(
    item: SparseCoordinateOperatorArchiveRecipe, restore: RestoreContext, /
) -> Any:
    import numpy as np

    from ...sparse._linear import SparseCoordinateOperator

    if not isinstance(item.accumulation_dtype, np.dtype):
        raise TypeError("Stored sparse accumulation dtype must be a NumPy dtype.")
    relation = restore(item.relation)
    source = restore(item.source)
    target = restore(item.target)
    properties = restore(item.properties)
    operator = SparseCoordinateOperator(
        relation,
        np.asarray(item.coefficients),
        source=source,
        target=target,
        properties=properties,
        operator_id=item.operator_id,
        accumulation_dtype=item.accumulation_dtype,
        block_shape=item.block_shape,
    )
    if (
        operator.operator_id != item.operator_id
        or operator.accumulation_dtype != item.accumulation_dtype
        or operator.block_shape != item.block_shape
        or not np.array_equal(
            np.asarray(operator.coefficients), np.asarray(item.coefficients)
        )
    ):
        raise ValueError("Stored sparse operator differs from its owner fields.")
    return operator


def _restore_fe_spec_projection(item: Any, _restore: RestoreContext, /) -> Any:
    return item.rebuild()


def _restore_array_space_recipe(item: Any, restore: RestoreContext, /) -> Any:
    pairing = restore(item.pairing)
    return item.rebuild(pairing)


def _restore_operator_pairing_recipe(item: Any, restore: RestoreContext, /) -> Any:
    from ...linalg._policies import LinearSolvePolicy

    operator = restore(item.operator)
    policy = _rebuild_policy(restore(item.solve_policy), restore)
    if type(policy) is not LinearSolvePolicy:
        raise TypeError("Stored Riesz recipe lost its LinearSolvePolicy.")
    return item.rebuild(operator, policy)


def _restore_edge_relation(item: Any, _restore: RestoreContext, /) -> Any:
    import numpy as np

    from ...sparse._relation import EdgeRelation

    relation = EdgeRelation(
        item.source_indices,
        item.target_indices,
        source_size=item.source_size,
        target_size=item.target_size,
        valid=item.valid,
    )
    if (
        relation.source_size != item.source_size
        or relation.target_size != item.target_size
        or not np.array_equal(relation.source_indices, item.source_indices)
        or not np.array_equal(relation.target_indices, item.target_indices)
        or not np.array_equal(relation.valid, item.valid)
    ):
        raise ValueError("Stored sparse relation differs from its exact rows.")
    return relation


def _restore_operator_properties(item: Any, _restore: RestoreContext, /) -> Any:
    from ...linalg._properties import OperatorProperties

    properties = OperatorProperties(
        diagonal=item.diagonal,
        triangular=item.triangular,
        self_adjoint=item.self_adjoint,
        positive_definite=item.positive_definite,
        positive_semidefinite=item.positive_semidefinite,
        block_diagonal=item.block_diagonal,
        rank=item.rank,
        evidence=dict(item.evidence),
    )
    if model_structure_recipe(properties) != model_structure_recipe(item):
        raise ValueError("Stored operator properties changed on restoration.")
    return properties


def _restore_euclidean_pairing(item: Any, _restore: RestoreContext, /) -> Any:
    from ...linalg._pairings import EuclideanPairing

    pairing = EuclideanPairing()
    if pairing.pairing_id != item.pairing_id:
        raise ValueError("Stored Euclidean pairing identity changed.")
    return pairing


def _restore_diagonal_pairing(item: Any, _restore: RestoreContext, /) -> Any:
    import numpy as np

    from ...linalg._pairings import DiagonalPairing

    pairing = DiagonalPairing(item.weights, pairing_id=item.pairing_id)
    if pairing.pairing_id != item.pairing_id or not np.array_equal(
        pairing.weights, item.weights
    ):
        raise ValueError("Stored diagonal pairing differs from its weights.")
    return pairing


def _restore_linear_solve_policy(item: Any, restore: RestoreContext, /) -> Any:
    return _rebuild_policy(item, restore)


def _restore_cell_mesh(item: Any, _restore: RestoreContext, /) -> Any:
    from ...discretization._cell_mesh import CellMesh

    return CellMesh.from_stored_fields(item)


def _reject_hp_owner_value(_item: Any, _restore: RestoreContext, /) -> NoReturn:
    raise ValueError("HP geometry and refinement require their source owner.")


def _restore_hp_topology(item: Any, _restore: RestoreContext, /) -> Any:
    from ...discretization.fem._hp import FiniteElementHPTopology

    rebuilt = FiniteElementHPTopology(
        item.cell_kind,
        item.topology_id,
        item.cell_global_ids,
        item.allocated,
        item.active,
        item.cell_degrees,
        root_cell_ids=item.root_cell_ids,
        path_codes=item.path_codes,
        levels=item.levels,
        parent_slots=item.parent_slots,
        child_slots=item.child_slots,
        child_valid=item.child_valid,
    )
    if not _same_restore_content(rebuilt, item):
        raise ValueError("Stored hp topology differs from its constructor.")
    return rebuilt


def _restore_hp_lineage(item: Any, _restore: RestoreContext, /) -> Any:
    import numpy as np

    from ...discretization.fem._hp import FiniteElementHPLineage

    codes = np.asarray(item.relation_codes)
    if codes.ndim != 1 or np.any((codes < 0) | (codes > 2)):
        raise ValueError("Stored hp lineage relation codes are invalid.")
    names = ("unchanged", "refinement", "coarsening")
    rebuilt = FiniteElementHPLineage(
        item.source_topology_id,
        item.target_topology_id,
        item.source_capacity,
        item.target_capacity,
        item.source_slots,
        item.target_slots,
        tuple(names[int(code)] for code in codes),
        valid=item.valid,
    )
    if not _same_restore_content(rebuilt, item):
        raise ValueError("Stored hp lineage differs from its constructor.")
    return rebuilt


def _restore_reference_cell_map_witnesses(item: Any, _restore: RestoreContext, /) -> Any:
    from ...discretization._nested_reference_types import (
        ReferenceCellMapWitnesses,
        validate_reference_cell_map_witnesses,
    )

    witness = ReferenceCellMapWitnesses(
        item.target_cell_ids,
        item.source_cell_ids,
        item.target_cell_kind,
        item.source_cell_kind,
        item.source_reference_vertices,
        item.source_reference_exact_vertices,
        item.source_reference_chart_arguments,
    )
    validate_reference_cell_map_witnesses(witness)
    return witness


def _restore_reference_cell_partition(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization._nested_reference_types import (
        ReferenceCellPartition,
        validate_reference_cell_partition,
    )

    partition = ReferenceCellPartition(tuple(restore(group) for group in item.maps))
    validate_reference_cell_partition(partition)
    return partition


def _restore_cell_geometry_transition(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization._cell_geometry_transition_types import (
        CellGeometryTransition,
        CellGeometryTransitionEvidence,
    )
    from .._mixed_adaptation import _require_retained_bank_origin
    from .._surface_source_archive import _geometry

    source = restore(item.source_mesh)
    target = restore(item.target_mesh)
    stored_evidence = item.evidence
    evidence = CellGeometryTransitionEvidence(
        stored_evidence.kind,
        reference_map_count=stored_evidence.reference_map_count,
        refinement_map_count=stored_evidence.refinement_map_count,
        coarsening_map_count=stored_evidence.coarsening_map_count,
        continuity_residual=stored_evidence.continuity_residual,
        approximation_bound=stored_evidence.approximation_bound,
    )
    if evidence.evidence_id != stored_evidence.evidence_id:
        raise ValueError("Stored geometry transition evidence changed.")
    source_geometry = _geometry(item.source_geometry, source)
    target_geometry = _geometry(item.target_geometry, target)
    _require_retained_bank_origin(source_geometry, target_geometry)
    transition = CellGeometryTransition(
        source,
        source_geometry,
        target,
        target_geometry,
        evidence=evidence,
        reference_map=restore(item.reference_map),
        refinement=restore(item.refinement),
        coarsening=restore(item.coarsening),
        coarsening_partition=restore(item.coarsening_partition),
    )
    if transition.transition_id != item.transition_id:
        raise ValueError("Stored geometry transition identity changed.")
    return transition


def _restore_exact_periodic_algebraic_source(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource

    source = ExactPeriodicAlgebraicSource.from_stored_fields(item)
    if not _same_model_content(source, item):
        raise ValueError(
            "Stored exact periodic algebraic source differs from its constructor."
        )
    return source


def _restore_exact_plc_cell_geometry_source(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...discretization._exact_plc_geometry import ExactPlcCellGeometrySource

    source = ExactPlcCellGeometrySource.from_stored_fields(item)
    if not _same_model_content(source, item):
        raise ValueError("Stored exact PLC source differs from its constructor.")
    return source


def _restore_mapped_power_cell_geometry_source(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...discretization._mapped_power_geometry import MappedPowerCellGeometrySource

    return MappedPowerCellGeometrySource.from_stored_fields(item)


def _restore_hilbert_complex(item: Any, restore: RestoreContext, /) -> Any:
    from ...linalg._complexes import HilbertComplex

    spaces = tuple(restore(space) for space in item.spaces)
    differentials = tuple(restore(value) for value in item.differentials)
    rebuilt = HilbertComplex(spaces, differentials, complex_id=item.complex_id)
    if rebuilt.complex_id != item.complex_id:
        raise ValueError("Stored Hilbert complex identity changed.")
    return rebuilt


def _restore_complex_map(item: Any, restore: RestoreContext, /) -> Any:
    from ...linalg._complexes import ComplexMap

    rebuilt = ComplexMap(
        restore(item.source),
        restore(item.target),
        tuple(restore(value) for value in item.maps),
        map_id=item.map_id,
        degree_offset=item.degree_offset,
    )
    if (
        rebuilt.map_id != item.map_id
        or rebuilt.first_degree != item.first_degree
        or rebuilt.degree_offset != item.degree_offset
    ):
        raise ValueError("Stored FE complex-map identity changed.")
    return rebuilt


def _restore_sparse_transfer_entry_evidence(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...discretization.fem._de_rham import SparseTransferEntryEvidence

    return SparseTransferEntryEvidence(
        item.degree,
        item.source_size,
        item.target_size,
        item.target_indices,
        item.source_indices,
        item.absolute_error_bounds,
        item.exact_integral_counts,
        item.enclosed_integral_counts,
    )


def _restore_sparse_commuting_evidence(item: Any, _restore: RestoreContext, /) -> Any:
    from ...discretization.fem._de_rham import SparseCommutingEvidence

    return SparseCommutingEvidence(
        item.kind,
        item.degree,
        item.source_size,
        item.target_size,
        item.target_indices,
        item.source_indices,
        item.observed_defects,
        item.integration_error_bounds,
        item.roundoff_error_bounds,
    )


def _restore_fe_transfer_result(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization.fem._de_rham import FiniteElementTransferResult

    rebuilt = FiniteElementTransferResult(
        restore(item.complex_map),
        tuple(restore(value) for value in item.entry_evidence),
        tuple(restore(value) for value in item.commuting_evidence),
        None if item.integration_policy is None else restore(item.integration_policy),
        item.exact_integral_count,
        item.enclosed_integral_count,
        constraint_evidence=tuple(restore(value) for value in item.constraint_evidence),
        expected_evidence_id=item.evidence_id,
    )
    if rebuilt.transfer_id != item.transfer_id or rebuilt.evidence_id != item.evidence_id:
        raise ValueError("Stored FE transfer identity changed.")
    return rebuilt


def _restore_periodic_fe_transfer(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization.fem._de_rham import PeriodicFiniteElementTransfer

    return PeriodicFiniteElementTransfer(
        restore(item.complex_map),
        restore(item.lifted_transfer_result),
        restore(item.quotient_transfer_result),
        tuple(restore(value) for value in item.source_lifts),
        tuple(restore(value) for value in item.source_collapses),
        tuple(restore(value) for value in item.target_lifts),
        tuple(restore(value) for value in item.target_collapses),
        item.source_orbit_map_ids,
        item.target_orbit_map_ids,
        item.source_active_indices,
        item.target_active_indices,
        item.boundary,
        item.source_closure_defects,
        item.target_closure_defects,
        item.source_nilpotency_defects,
        item.target_nilpotency_defects,
        item.deck_descent_defects,
        item.deck_descent_error_bounds,
        item.commuting_defects,
        item.commuting_error_bounds,
        item.transfer_id,
    )


def _restore_distributed_fe_transfer(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization.fem._de_rham import _distribute_transfer_result

    transfer_result = restore(item.transfer_result)
    if not isinstance(item.degree_maps, tuple) or any(
        type(value).__module__ != "phydrax.discretization._distributed_field"
        or type(value).__name__ != "DistributedSparseTransfer"
        for value in item.degree_maps
    ):
        raise TypeError("Distributed FE maps lost their typed owner rows.")
    part_counts = {value.part_count for value in item.degree_maps}
    if len(part_counts) != 1:
        raise ValueError("Distributed FE degrees do not share a partition count.")
    part_count = next(iter(part_counts))
    rebuilt = _distribute_transfer_result(
        transfer_result,
        tuple(value.source_owner for value in item.degree_maps),
        tuple(value.target_owner for value in item.degree_maps),
        part_count,
    )
    if rebuilt.transfer_id != item.transfer_id:
        raise ValueError("Distributed FE transfer identity changed.")
    return rebuilt


def _restore_composition_dependency(item: Any, _restore: RestoreContext, /) -> Any:
    from ...lifecycle._composition_rebind import CompositionDependency

    return CompositionDependency(item.entry_id, item.facet, item.bound_id)


def _restore_composition_entry(item: Any, restore: RestoreContext, /) -> Any:
    from ...lifecycle._composition_rebind import CompositionEntry

    entry = CompositionEntry(
        restore(item.value),
        entry_id=item.entry_id,
        role=item.role,
        owner_id=item.owner_id,
        structure_id=item.structure_id,
        revision_id=item.revision_id,
        semantics_id=item.semantics_id,
        dependencies=tuple(restore(value) for value in item.dependencies),
    )
    if entry.entry_id != item.entry_id:
        raise ValueError("Stored Composition entry identity changed.")
    return entry


def _restore_owner_local_remap_composition(item: Any, restore: RestoreContext, /) -> Any:
    from ..._execution_runtime import ExecutionGroup
    from ...discretization._view_support import OwnerLocalCellGeometry
    from ...discretization.finite_volume._owner_local_remap import (
        PreparedOwnerLocalConservativeRemap,
    )
    from ...lifecycle._composition_rebind import Composition, CompositionEntry
    from .._contracts import VolumeMeshingSpec

    execution_group = restore.execution_group
    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("Owner-local remap restore requires its explicit ExecutionGroup.")
    entries = {entry.entry_id: entry for entry in item.entries}
    stored_specification = entries["owner-local/specification"].value
    if type(stored_specification) is not VolumeMeshingSpec:
        raise TypeError("Owner-local remap lost its current volume spec.")
    specification = VolumeMeshingSpec.from_stored_fields(stored_specification)
    stored_view = entries["owner-local/view"].value
    if type(stored_view) is not OwnerLocalCellGeometry:
        raise TypeError("Owner-local remap lost its current geometry view.")
    view = OwnerLocalCellGeometry.from_stored_fields(
        stored_view,
        execution_group,
        current_specification=specification,
        axis_name="model_archive_owner_local_remap_restore",
    )
    stored_remap = entries["owner-local/remap"].value
    if type(stored_remap) is not PreparedOwnerLocalConservativeRemap:
        raise TypeError("Owner-local remap lost its prepared transfer.")
    remap = PreparedOwnerLocalConservativeRemap.from_stored_fields(
        stored_remap,
        view,
        view,
        execution_group,
    )
    rebuilt_values: dict[str, Any] = {
        "owner-local/specification": specification,
        "owner-local/view": view,
        "owner-local/remap": remap,
    }
    rebuilt_entries = tuple(
        CompositionEntry(
            rebuilt_values[entry.entry_id],
            entry_id=entry.entry_id,
            role=entry.role,
            owner_id=entry.owner_id,
            structure_id=entry.structure_id,
            revision_id=entry.revision_id,
            semantics_id=entry.semantics_id,
            dependencies=tuple(restore(dependency) for dependency in entry.dependencies),
        )
        for entry in item.entries
    )
    composition = Composition(rebuilt_entries, boundary_id=item.boundary_id)
    if (
        composition.composition_id != item.composition_id
        or specification.specification_id
        != entries["owner-local/specification"].revision_id
        or view.distribution_id != entries["owner-local/view"].revision_id
        or remap.remap_id != entries["owner-local/remap"].revision_id
    ):
        raise ValueError("Owner-local remap archive changed its current binding.")
    return composition


def _restore_owner_local_adaptive_composition(
    item: Any, restore: RestoreContext, /
) -> Any:
    from ..._execution_runtime import ExecutionGroup
    from ...discretization._view_support import OwnerLocalCellGeometry
    from ...graph._partition import GraphPartitionPlan
    from ...lifecycle._composition_rebind import Composition, CompositionEntry
    from .._contracts import SurfaceMeshingSpec, VolumeMeshingSpec

    execution_group = restore.execution_group
    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError(
            "Owner-local adaptive restore requires its explicit source ExecutionGroup."
        )
    entries = {entry.entry_id: entry for entry in item.entries}
    stored_specification = entries["owner-local-adaptive/specification"].value
    if type(stored_specification) is SurfaceMeshingSpec:
        specification: Any = SurfaceMeshingSpec.from_stored_fields(stored_specification)
    elif type(stored_specification) is VolumeMeshingSpec:
        specification = VolumeMeshingSpec.from_stored_fields(stored_specification)
    else:
        raise TypeError("Owner-local adaptive archive lost its current spec.")
    stored_plan = entries["owner-local-adaptive/graph-plan"].value
    if type(stored_plan) is not GraphPartitionPlan:
        raise TypeError("Owner-local adaptive archive lost its graph partition plan.")
    graph_partition_plan = GraphPartitionPlan.from_stored_fields(stored_plan)
    stored_view = entries["owner-local-adaptive/view"].value
    if type(stored_view) is not OwnerLocalCellGeometry:
        raise TypeError("Owner-local adaptive archive lost its compact source view.")
    view = OwnerLocalCellGeometry.from_stored_fields(
        stored_view,
        execution_group,
        current_specification=specification,
        graph_partition_plan=graph_partition_plan,
        axis_name="model_archive_owner_local_restore",
    )
    rebuilt_values: dict[str, Any] = {
        "owner-local-adaptive/specification": specification,
        "owner-local-adaptive/graph-plan": graph_partition_plan,
        "owner-local-adaptive/view": view,
    }
    rebuilt_entries = tuple(
        CompositionEntry(
            rebuilt_values[entry.entry_id],
            entry_id=entry.entry_id,
            role=entry.role,
            owner_id=entry.owner_id,
            structure_id=entry.structure_id,
            revision_id=entry.revision_id,
            semantics_id=entry.semantics_id,
            dependencies=tuple(restore(dependency) for dependency in entry.dependencies),
        )
        for entry in item.entries
    )
    composition = Composition(rebuilt_entries, boundary_id=item.boundary_id)
    if (
        composition.composition_id != item.composition_id
        or specification.specification_id
        != entries["owner-local-adaptive/specification"].revision_id
        or graph_partition_plan.plan_id
        != entries["owner-local-adaptive/graph-plan"].revision_id
        or view.distribution_id != entries["owner-local-adaptive/view"].revision_id
    ):
        raise ValueError("Owner-local adaptive archive changed its current binding.")
    return composition


def _collect_nested_sided_scopes(
    entries: tuple[Any, ...], pending_sided_scopes: list[Any], scope_start: int, /
) -> None:
    from ...geometry.brep._model import BRepModel
    from ...geometry.brep._partition import BRepPartitionResult
    from ...lifecycle._composition_rebind import Composition
    from .._scope import MeshingScope

    visited: set[int] = set()
    nested: list[object] = [entry.value for entry in entries]
    while nested:
        value = nested.pop()
        if id(value) in visited:
            continue
        visited.add(id(value))
        if type(value) is MeshingScope:
            if value.side_records and all(
                value is not existing for existing in pending_sided_scopes[scope_start:]
            ):
                pending_sided_scopes.append(value)
            continue
        if type(value) in (BRepModel, BRepPartitionResult, Composition):
            continue
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            nested.extend(
                getattr(value, field.name) for field in dataclasses.fields(value)
            )
        elif isinstance(value, (tuple, list, set, frozenset)):
            nested.extend(value)
        elif isinstance(value, Mapping):
            nested.extend(value.values())


def _restore_general_composition(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry.brep._model import BRepModel
    from ...geometry.brep._partition import BRepPartitionResult
    from ...lifecycle._composition_rebind import Composition, CompositionEntry
    from .._contracts import SurfaceMeshingSpec, VolumeMeshingSpec
    from .._controls import PatchControl
    from .._scope import MeshingScope

    previous = restore.in_composition
    graph_start = len(restore.pending_graphs)
    selection_start = len(restore.pending_selections)
    scope_start = len(restore.pending_sided_scopes)
    restore.in_composition = True
    try:
        entries = tuple(restore(entry) for entry in item.entries)
    finally:
        restore.in_composition = previous
    graphs = tuple(
        graph
        for entry in entries
        if type(entry.value) is BRepPartitionResult
        for graph in (
            entry.value.association_graph,
            *(value for _, value in entry.value.operand_association_graphs),
        )
    )
    for graph in restore.pending_graphs[graph_start:]:
        if not any(_same_restore_content(graph, owner) for owner in graphs):
            raise ValueError("CAD graph has no replayed owning partition.")
    for selection in restore.pending_selections[selection_start:]:
        inventories = tuple(
            revision
            for graph in graphs
            for revision in (graph.source_revision, graph.target_revision)
            if revision.revision_id == selection.revision_id
        )
        if not inventories or any(
            inventory != inventories[0] for inventory in inventories
        ):
            raise ValueError("CAD selection has no unique current graph inventory.")
        for selector in selection.selectors:
            if inventories[0].select(selector.occurrence_id) != selector:
                raise ValueError("CAD selection does not match its current inventory.")
    models = tuple(
        entry.value if type(entry.value) is BRepModel else entry.value.model
        for entry in entries
        if type(entry.value) in (BRepModel, BRepPartitionResult)
    )
    _collect_nested_sided_scopes(entries, restore.pending_sided_scopes, scope_start)
    validated: dict[int, MeshingScope] = {}
    scope_owners: dict[int, BRepModel] = {}
    for scope in restore.pending_sided_scopes[scope_start:]:
        owners = tuple(
            model
            for model in models
            if (model.source_id, model.source_revision)
            == (scope.source_id, scope.source_revision)
        )
        if not owners or any(model.model_id != owners[0].model_id for model in owners):
            raise ValueError("Sided scope requires one replayed current source model.")
        validated[id(scope)] = MeshingScope.from_stored_fields(
            scope, source_model=owners[0]
        )
        scope_owners[id(scope)] = owners[0]

    def rebuilt_entry_value(value: Any) -> Any:
        if id(value) in validated:
            return validated[id(value)]
        if type(value) is PatchControl and value.scope.side_records:
            return PatchControl.from_stored_fields(
                value, source_model=scope_owners[id(value.scope)]
            )
        if type(value) in (SurfaceMeshingSpec, VolumeMeshingSpec):
            primary = (
                value.scope if type(value) is SurfaceMeshingSpec else value.boundary_scope
            )
            owners = tuple(
                model
                for model in models
                if (model.source_id, model.source_revision)
                == (primary.source_id, primary.source_revision)
            )
            if owners:
                return type(value).from_stored_fields(value, source_model=owners[0])
            if type(value) is SurfaceMeshingSpec:
                return SurfaceMeshingSpec.from_stored_fields(value)
        return value

    entries = tuple(
        CompositionEntry(
            rebuilt_entry_value(entry.value),
            entry_id=entry.entry_id,
            role=entry.role,
            owner_id=entry.owner_id,
            structure_id=entry.structure_id,
            revision_id=entry.revision_id,
            semantics_id=entry.semantics_id,
            dependencies=entry.dependencies,
        )
        for entry in entries
    )
    del restore.pending_sided_scopes[scope_start:]
    del restore.pending_graphs[graph_start:]
    del restore.pending_selections[selection_start:]
    composition = Composition(entries, boundary_id=item.boundary_id)
    if model_structure_recipe(composition) != model_structure_recipe(item):
        raise ValueError("Stored Composition content changed.")
    return composition


def _restore_composition(item: Any, restore: RestoreContext, /) -> Any:
    remap_ids = {
        "owner-local/specification",
        "owner-local/view",
        "owner-local/remap",
    }
    if set(item.entry_ids) == remap_ids:
        return _restore_owner_local_remap_composition(item, restore)
    adaptive_ids = {
        "owner-local-adaptive/specification",
        "owner-local-adaptive/graph-plan",
        "owner-local-adaptive/view",
    }
    if set(item.entry_ids) == adaptive_ids:
        return _restore_owner_local_adaptive_composition(item, restore)
    if frozenset(item.entry_ids) == PERIODIC_FINITE_ELEMENT_TRANSFER_ROOT_ENTRY_IDS:
        return _restore_periodic_finite_element_transfer_root(item, restore)
    return _restore_general_composition(item, restore)


def _register_core_discretization_archive_types() -> None:
    from ...discretization._adaptive_simplex import AdaptiveSimplexStatus
    from ...discretization._axis import AxisDiscretization
    from ...discretization._axis_domain import AxisDomain
    from ...discretization._cell_complex import (
        IntervalConnectivity,
        PolygonalConnectivity,
        PolyhedralConnectivity,
        TetrahedralConnectivity,
    )
    from ...discretization._cell_geometry import (
        BarycentricCellGeometryElement,
        CellGeometryRestrictionSource,
        CellGeometrySpec,
        CellVertexGeometryElement,
        LayerColumnCellGeometryElement,
        PerCellRestrictedCellGeometryElement,
        PolynomialComposedCellGeometryElement,
        RationalComposedCellGeometryElement,
        RestrictedCellGeometryElement,
        SplineCellGeometryElement,
    )
    from ...discretization._cell_geometry_transition_types import (
        CellGeometryTransition,
        CellGeometryTransitionEvidence,
    )
    from ...discretization._cell_geometry_validity import (
        CellValidityCertificate,
        CellValidityPolicy,
    )
    from ...discretization._cell_mesh import (
        CellBlock,
        CellMesh,
        EmptyLocalCellMeshAuthority,
        PolyhedralBlock,
        SimplicialConnectivity,
    )
    from ...discretization._distributed_field import (
        _TransferExchange,
        DistributedSparseTransfer,
    )
    from ...discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource
    from ...discretization._exact_plc_geometry import ExactPlcCellGeometrySource
    from ...discretization._exact_power_geometry import (
        ExactPeriodicPowerSourceContext,
        ExactPowerCellGeometrySource,
    )
    from ...discretization._fv_precision import FiniteVolumePrecisionPolicy
    from ...discretization._hexahedral import HexahedralConnectivity
    from ...discretization._mapped_power_geometry import MappedPowerCellGeometrySource
    from ...discretization._measure import DiscreteMeasure
    from ...discretization._nested_reference_types import (
        NestedReferenceWitnesses,
        ReferenceCellMapWitnesses,
        ReferenceCellPartition,
    )
    from ...discretization._partition import CellPartition
    from ...discretization._periodic_cell import PeriodicCell
    from ...discretization._periodic_exact import PeriodicIsometryGroup
    from ...discretization._periodic_topology import PeriodicMeshTopology
    from ...discretization._sphere_chart_records import (
        PreparedSphereChartDeformation,
        PreparedSphereChartOccurrence,
        PreparedSphereChartPiece,
    )
    from ...discretization._support import DiscreteSupport
    from ...discretization._surface_chart_records import (
        PreparedSurfaceChartDeformation,
        PreparedSurfaceChartOccurrence,
        PreparedSurfaceChartPiece,
        SurfaceChartWitness,
        SurfaceChartWitnessArchiveRecipe,
        SurfaceRootMeshCellBinding,
    )
    from ...discretization._tensor_entities import StructuredAxis, TensorEntityLayout
    from ...discretization._tensor_support import GridLocation, PreparedTensorGrid
    from ...discretization._topology import (
        CellComplexTopology,
        EntitySet,
        EntitySubset,
        OrientedIncidence,
        TensorTopology,
    )
    from ...discretization._view_support import (
        OwnerLocalCellBlock,
        OwnerLocalCellGeometry,
    )

    _register_artifact_types(
        (
            ("phydrax.discretization", CellBlock),
            ("phydrax.discretization", EmptyLocalCellMeshAuthority),
            ("phydrax.discretization", CellComplexTopology),
            ("phydrax.discretization", CellGeometryRestrictionSource),
            ("phydrax.discretization", ExactPeriodicAlgebraicSource),
            ("phydrax.discretization", ExactPlcCellGeometrySource),
            ("phydrax.discretization", ExactPowerCellGeometrySource),
            ("phydrax.discretization", ExactPeriodicPowerSourceContext),
            ("phydrax.discretization", MappedPowerCellGeometrySource),
            ("phydrax.discretization", CellGeometrySpec),
            ("phydrax.discretization", OwnerLocalCellBlock),
            ("phydrax.discretization", OwnerLocalCellGeometry),
            ("phydrax.discretization", CellMesh),
            ("phydrax.discretization", CellPartition),
            ("phydrax.discretization", CellValidityCertificate),
            ("phydrax.discretization", CellVertexGeometryElement),
            ("phydrax.discretization", BarycentricCellGeometryElement),
            ("phydrax.discretization", LayerColumnCellGeometryElement),
            ("phydrax.discretization", PerCellRestrictedCellGeometryElement),
            ("phydrax.discretization", PolynomialComposedCellGeometryElement),
            ("phydrax.discretization", RestrictedCellGeometryElement),
            ("phydrax.discretization", SplineCellGeometryElement),
            ("phydrax.discretization", RationalComposedCellGeometryElement),
            ("phydrax.discretization", CellValidityPolicy),
            ("phydrax.discretization", CellGeometryTransition),
            ("phydrax.discretization", CellGeometryTransitionEvidence),
            ("phydrax.discretization", NestedReferenceWitnesses),
            ("phydrax.discretization", ReferenceCellMapWitnesses),
            ("phydrax.discretization", ReferenceCellPartition),
            ("phydrax.discretization", SurfaceChartWitness),
            ("phydrax.discretization", SurfaceChartWitnessArchiveRecipe),
            ("phydrax.discretization", PreparedSurfaceChartDeformation),
            ("phydrax.discretization", PreparedSurfaceChartPiece),
            ("phydrax.discretization", PreparedSurfaceChartOccurrence),
            ("phydrax.discretization", PreparedSphereChartDeformation),
            ("phydrax.discretization", PreparedSphereChartPiece),
            ("phydrax.discretization", PreparedSphereChartOccurrence),
            ("phydrax.discretization", SurfaceRootMeshCellBinding),
            ("phydrax.discretization", DiscreteSupport),
            ("phydrax.discretization", EntitySet),
            ("phydrax.discretization", EntitySubset),
            ("phydrax.discretization", GridLocation),
            ("phydrax.discretization", IntervalConnectivity),
            ("phydrax.discretization", OrientedIncidence),
            ("phydrax.discretization", PeriodicCell),
            ("phydrax.discretization", PeriodicIsometryGroup),
            ("phydrax.discretization", PeriodicMeshTopology),
            ("phydrax.discretization", HexahedralConnectivity),
            ("phydrax.discretization", PolygonalConnectivity),
            ("phydrax.discretization", PolyhedralBlock),
            ("phydrax.discretization", PolyhedralConnectivity),
            ("phydrax.discretization", PreparedTensorGrid),
            ("phydrax.discretization", SimplicialConnectivity),
            ("phydrax.discretization", StructuredAxis),
            ("phydrax.discretization", TensorEntityLayout),
            ("phydrax.discretization", TensorTopology),
            ("phydrax.discretization", TetrahedralConnectivity),
            ("phydrax.discretization", AxisDiscretization),
            ("phydrax.discretization", AxisDomain),
            ("phydrax.discretization", DiscreteMeasure),
            ("phydrax.discretization", DistributedSparseTransfer),
            ("phydrax.discretization", _TransferExchange),
            ("phydrax.discretization", AdaptiveSimplexStatus),
            ("phydrax.discretization", FiniteVolumePrecisionPolicy),
        )
    )


def _register_fe_linalg_solver_archive_types() -> None:
    from ...discretization.fem._de_rham import (
        DistributedFiniteElementTransfer,
        FiniteElementTransferResult,
        PeriodicFiniteElementTransfer,
        SparseCommutingEvidence,
        SparseTransferEntryEvidence,
    )
    from ...discretization.fem._distributed import FiniteElementDofOwnership
    from ...discretization.fem._hp import FiniteElementHPLineage, FiniteElementHPTopology
    from ...discretization.fem._hp_runtime import (
        FiniteElementHPGeometry,
        FiniteElementHPRefinementResult,
    )
    from ...discretization.fem._reference import FiniteElementSpec
    from ...discretization.fem._topology_transfer import FiniteElementTopologyTransfer
    from ...discretization.finite_volume._owner_local_remap import (
        OwnerLocalConservativeRemapEvidence,
        PreparedOwnerLocalConservativeRemap,
    )
    from ...discretization.finite_volume._unstructured_remap import (
        UnstructuredConservativeRemapPlan,
        UnstructuredRemapReport,
    )
    from ...equations._finite_element_material import (
        MaterialCheckpointPayload,
        MaterialSiteId,
        MaterialSiteOwnership,
        MaterialState,
        MaterialTransaction,
    )
    from ...exterior._form_type import FormType, FormValueSpec
    from ...graph._distributed_partition import DistributedGraphPartitionResult
    from ...graph._partition import GraphPartitionPlan
    from ...lifecycle._composition_rebind import (
        Composition,
        CompositionDependency,
        CompositionEntry,
    )
    from ...linalg._complexes import ComplexMap, HilbertComplex
    from ...linalg._equilibration import EquilibrationPolicy
    from ...linalg._materialization import MaterializationPolicy
    from ...linalg._operator_pairing import OperatorPairing, OperatorPairingArchiveRecipe
    from ...linalg._pairings import DiagonalPairing, EuclideanPairing
    from ...linalg._policies import (
        AutoLinearMethod,
        DenseCholesky,
        DenseLU,
        DifferentiationPolicy,
        FailurePolicy,
        FGMRES,
        GMRES,
        LinearDerivativeSolvePolicy,
        LinearSolvePolicy,
        MixedPrecisionPolicy,
        PCG,
        RankPolicy,
        SolveResourcePolicy,
        TolerancePolicy,
    )
    from ...linalg._preconditioning import (
        JacobiPreconditionerBuilder,
        LinearSolvePreconditionerBuilder,
        PreconditioningPolicy,
    )
    from ...linalg._properties import OperatorCapabilities, OperatorProperties
    from ...linalg._refinement import (
        IterativeRefinement,
        RefinementAcceptancePolicy,
    )
    from ...linalg._spaces import ArraySpace, ArraySpaceArchiveRecipe
    from ...solver._finite_element_schedule import (
        FiniteElementAcceptedElementRecipe,
        FiniteElementAcceptedFieldLayoutRecipe,
        FiniteElementAcceptedState,
        FiniteElementFieldTransferSemantics,
        FiniteElementRestartManifest,
        FiniteElementRestartStateAssociation,
        FiniteElementRestartStateLayout,
        FiniteElementRestartStateRole,
    )
    from ...solver._finite_volume_content import FiniteVolumeConservativeContentState
    from ...solver._finite_volume_runtime import FiniteVolumeOwnerLocalCellStateBankSpec
    from ...sparse._linear import SparseLinearMap
    from ...sparse._relation import EdgeRelation

    _register_artifact_types(
        (
            ("phydrax.discretization.fem", FiniteElementSpec),
            ("phydrax.discretization.fem", FiniteElementHPLineage),
            ("phydrax.discretization.fem", FiniteElementHPTopology),
            ("phydrax.discretization.fem", FiniteElementHPGeometry),
            ("phydrax.discretization.fem", FiniteElementHPRefinementResult),
            ("phydrax.discretization.fem", FiniteElementTransferResult),
            ("phydrax.discretization.fem", DistributedFiniteElementTransfer),
            ("phydrax.discretization.fem", FiniteElementTopologyTransfer),
            ("phydrax.discretization.fem", PeriodicFiniteElementTransfer),
            ("phydrax.discretization.fem", SparseCommutingEvidence),
            ("phydrax.discretization.fem", SparseTransferEntryEvidence),
            ("phydrax.discretization.fem", FiniteElementDofOwnership),
            (
                "phydrax.discretization.finite_volume",
                UnstructuredConservativeRemapPlan,
            ),
            ("phydrax.discretization.finite_volume", UnstructuredRemapReport),
            (
                "phydrax.discretization.finite_volume",
                OwnerLocalConservativeRemapEvidence,
            ),
            (
                "phydrax.discretization.finite_volume",
                PreparedOwnerLocalConservativeRemap,
            ),
            ("phydrax.linalg", ArraySpace),
            ("phydrax.linalg", ComplexMap),
            ("phydrax.linalg", HilbertComplex),
            ("phydrax.linalg", EuclideanPairing),
            ("phydrax.linalg", DiagonalPairing),
            ("phydrax.linalg", OperatorCapabilities),
            ("phydrax.linalg", OperatorProperties),
            ("phydrax.linalg", OperatorPairing),
            ("phydrax.linalg._operator_pairing", OperatorPairingArchiveRecipe),
            ("phydrax.linalg._spaces", ArraySpaceArchiveRecipe),
            ("phydrax.linalg._policies", AutoLinearMethod),
            ("phydrax.linalg._policies", DenseCholesky),
            ("phydrax.linalg._policies", DenseLU),
            ("phydrax.linalg._policies", FGMRES),
            ("phydrax.linalg._policies", GMRES),
            ("phydrax.linalg._policies", LinearSolvePolicy),
            ("phydrax.linalg._policies", MixedPrecisionPolicy),
            ("phydrax.linalg._policies", PCG),
            ("phydrax.linalg._policies", TolerancePolicy),
            ("phydrax.linalg._policies", RankPolicy),
            ("phydrax.linalg._policies", DifferentiationPolicy),
            ("phydrax.linalg._policies", FailurePolicy),
            ("phydrax.linalg._policies", LinearDerivativeSolvePolicy),
            ("phydrax.linalg._policies", SolveResourcePolicy),
            ("phydrax.linalg._materialization", MaterializationPolicy),
            ("phydrax.linalg._equilibration", EquilibrationPolicy),
            ("phydrax.linalg._refinement", IterativeRefinement),
            ("phydrax.linalg._refinement", RefinementAcceptancePolicy),
            ("phydrax.linalg._preconditioning", PreconditioningPolicy),
            ("phydrax.linalg._preconditioning", JacobiPreconditionerBuilder),
            ("phydrax.linalg._preconditioning", LinearSolvePreconditionerBuilder),
            ("phydrax.equations", MaterialCheckpointPayload),
            ("phydrax.equations", MaterialSiteId),
            ("phydrax.equations", MaterialSiteOwnership),
            ("phydrax.equations", MaterialState),
            ("phydrax.equations", MaterialTransaction),
            ("phydrax.exterior", FormType),
            ("phydrax.exterior", FormValueSpec),
            ("phydrax.lifecycle", Composition),
            ("phydrax.lifecycle", CompositionDependency),
            ("phydrax.lifecycle", CompositionEntry),
            ("phydrax.graph", GraphPartitionPlan),
            ("phydrax.graph", DistributedGraphPartitionResult),
            ("phydrax.sparse", EdgeRelation),
            ("phydrax.sparse", SparseLinearMap),
            ("phydrax.solver", FiniteElementAcceptedState),
            ("phydrax.solver", FiniteElementRestartManifest),
            ("phydrax.solver", FiniteElementRestartStateAssociation),
            ("phydrax.solver", FiniteElementRestartStateLayout),
            ("phydrax.solver", FiniteElementRestartStateRole),
            ("phydrax.solver", FiniteElementAcceptedStateArchiveRecipe),
            ("phydrax.solver", FiniteElementFieldBanksArchiveRecipe),
            ("phydrax.solver", FiniteElementFieldTransferSemantics),
            ("phydrax.solver", FiniteElementAcceptedFieldLayoutRecipe),
            ("phydrax.solver", FiniteElementAcceptedElementRecipe),
            ("phydrax.solver", FiniteVolumeConservativeContentState),
            ("phydrax.solver", FiniteVolumeOwnerLocalCellStateBankSpec),
            ("phydrax.solver", FiniteVolumeRuntimeStateArchiveRecipe),
            ("phydrax.solver", FiniteVolumeOwnerLocalCellStateBankArchiveRecipe),
            ("phydrax.solver", FiniteVolumeOversetPartSpecArchiveRecipe),
            ("phydrax.solver", FiniteVolumeOversetPolicyArchiveRecipe),
            ("phydrax.solver", FiniteVolumeOwnerLocalRepartitionContextArchiveRecipe),
            ("phydrax.model.archive", FiniteElementHPEpochArchiveRecipe),
            ("phydrax.model.archive", SparseCoordinateOperatorArchiveRecipe),
            ("phydrax.model.archive", PeriodicFiniteElementTransferArchiveRecipe),
            ("phydrax.model.archive", DistributedFiniteElementTransferArchiveRecipe),
        )
    )


def register_archive_types() -> None:
    """Register discretization, FE/HP, linalg, sparse, and solver archive types."""
    _register_core_discretization_archive_types()
    _register_fe_linalg_solver_archive_types()


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register discretization, FE/HP, linalg, sparse, and composition handlers."""
    from ..._model._structure import _FiniteElementSpecArchiveProjection
    from ...discretization._cell_geometry_transition_types import CellGeometryTransition
    from ...discretization._cell_mesh import CellMesh
    from ...discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource
    from ...discretization._exact_plc_geometry import ExactPlcCellGeometrySource
    from ...discretization._mapped_power_geometry import MappedPowerCellGeometrySource
    from ...discretization._nested_reference_types import (
        ReferenceCellMapWitnesses,
        ReferenceCellPartition,
    )
    from ...discretization.fem._de_rham import (
        DistributedFiniteElementTransfer,
        FiniteElementTransferResult,
        PeriodicFiniteElementTransfer,
        SparseCommutingEvidence,
        SparseTransferEntryEvidence,
    )
    from ...discretization.fem._hp import FiniteElementHPLineage, FiniteElementHPTopology
    from ...discretization.fem._hp_runtime import (
        FiniteElementHPGeometry,
        FiniteElementHPRefinementResult,
    )
    from ...equations._finite_element_material import (
        MaterialCheckpointPayload,
        MaterialSiteId,
        MaterialSiteOwnership,
        MaterialState,
        MaterialTransaction,
    )
    from ...lifecycle._composition_rebind import (
        Composition,
        CompositionDependency,
        CompositionEntry,
    )
    from ...linalg._complexes import ComplexMap, HilbertComplex
    from ...linalg._operator_pairing import OperatorPairingArchiveRecipe
    from ...linalg._pairings import DiagonalPairing, EuclideanPairing
    from ...linalg._policies import LinearSolvePolicy
    from ...linalg._properties import OperatorProperties
    from ...linalg._spaces import ArraySpaceArchiveRecipe
    from ...sparse._relation import EdgeRelation

    register(FiniteElementHPEpochArchiveRecipe, _restore_hp_epoch_archive_recipe)
    register(MaterialSiteId, _restore_material_site_id)
    register(MaterialSiteOwnership, _restore_material_site_ownership)
    register(MaterialState, _restore_material_state)
    register(MaterialTransaction, _restore_material_transaction)
    register(MaterialCheckpointPayload, _restore_material_checkpoint_payload)
    register(
        SparseCoordinateOperatorArchiveRecipe,
        _restore_sparse_coordinate_operator_recipe,
    )
    register(_FiniteElementSpecArchiveProjection, _restore_fe_spec_projection)
    register(ArraySpaceArchiveRecipe, _restore_array_space_recipe)
    register(OperatorPairingArchiveRecipe, _restore_operator_pairing_recipe)
    register(EdgeRelation, _restore_edge_relation)
    register(OperatorProperties, _restore_operator_properties)
    register(EuclideanPairing, _restore_euclidean_pairing)
    register(DiagonalPairing, _restore_diagonal_pairing)
    register(LinearSolvePolicy, _restore_linear_solve_policy)
    register(CellMesh, _restore_cell_mesh)
    register(FiniteElementHPGeometry, _reject_hp_owner_value)
    register(FiniteElementHPRefinementResult, _reject_hp_owner_value)
    register(FiniteElementHPTopology, _restore_hp_topology)
    register(FiniteElementHPLineage, _restore_hp_lineage)
    register(ReferenceCellMapWitnesses, _restore_reference_cell_map_witnesses)
    register(ReferenceCellPartition, _restore_reference_cell_partition)
    register(CellGeometryTransition, _restore_cell_geometry_transition)
    register(ExactPeriodicAlgebraicSource, _restore_exact_periodic_algebraic_source)
    register(ExactPlcCellGeometrySource, _restore_exact_plc_cell_geometry_source)
    register(MappedPowerCellGeometrySource, _restore_mapped_power_cell_geometry_source)
    register(HilbertComplex, _restore_hilbert_complex)
    register(ComplexMap, _restore_complex_map)
    register(SparseTransferEntryEvidence, _restore_sparse_transfer_entry_evidence)
    register(SparseCommutingEvidence, _restore_sparse_commuting_evidence)
    register(FiniteElementTransferResult, _restore_fe_transfer_result)
    register(PeriodicFiniteElementTransfer, _restore_periodic_fe_transfer)
    register(DistributedFiniteElementTransfer, _restore_distributed_fe_transfer)
    register(CompositionDependency, _restore_composition_dependency)
    register(CompositionEntry, _restore_composition_entry)
    register(Composition, _restore_composition)
