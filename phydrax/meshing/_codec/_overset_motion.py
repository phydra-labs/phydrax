#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Overset registration and planar motion archive codecs and restore handlers."""

from __future__ import annotations

from typing import Any

from ..._model._archive_io import _same_model_content
from ..._model._archive_registry import (
    _register_artifact_types,
    restore_model_archive_value,
    RestoreContext,
    TypeRegistrar,
)
from ..._model._structure import (
    FiniteVolumeOversetPartSpecArchiveRecipe,
    model_archive_projection,
    NativePlanarMotionSourceArchiveRecipe,
    OversetRegistrationArchiveRecipe,
    PlanarMotionAdvanceArchiveRecipe,
)


def overset_registration_recipe(registration: Any, /) -> OversetRegistrationArchiveRecipe:
    """Capture the serial registration and source partition, excluding search caches."""
    from .._overset import OversetRegistration

    if type(registration) is not OversetRegistration:
        raise TypeError("Expected the actual overset registration owner.")
    if registration.assembly.owner_local or registration.assembly.couplings:
        raise ValueError("This archive requires an independently owned serial assembly.")
    return OversetRegistrationArchiveRecipe(
        tuple((part.name, part.part_id) for part in registration.assembly.parts),
        tuple(model_archive_projection(spec) for spec in registration.specs),
        model_archive_projection(registration.policy),
        registration.epoch,
        registration.predecessor_id,
        registration.connectivity_id,
        registration.partition_priority,
        model_archive_projection(registration.partition_sources),
        registration.assembly.assembly_id,
    )


def restore_overset_registration(
    recipe: OversetRegistrationArchiveRecipe, parts: tuple[Any, ...], /
) -> Any:
    """Bind declarative overset registration to independently restored accepted parts.

    The caller must invoke ``prepare()`` to rebuild and verify the actual
    connectivity and source-bound exact partition against the stored identity.
    """
    from ...solver._finite_volume_archive_context import (
        _finite_volume_archive_overset_part_spec,
        _finite_volume_archive_overset_policy,
    )
    from .._assembly import MeshAssembly, MeshPart
    from .._overset import OversetRegistration

    if type(recipe) is not OversetRegistrationArchiveRecipe:
        raise TypeError("Expected a canonical overset registration recipe.")
    if not isinstance(parts, tuple) or any(type(part) is not MeshPart for part in parts):
        raise TypeError(
            "Overset registration requires independently restored mesh parts."
        )
    by_name = {part.name: part for part in parts}
    if len(by_name) != len(parts) or set(by_name) != {
        name for name, _ in recipe.part_bindings
    }:
        raise ValueError("Stored overset part inventory differs from the restored parts.")
    ordered = tuple(by_name[name] for name, _ in recipe.part_bindings)
    if tuple((part.name, part.part_id) for part in ordered) != recipe.part_bindings:
        raise ValueError("Stored overset part revisions differ from the restored parts.")
    assembly = MeshAssembly(ordered)
    if assembly.assembly_id != recipe.assembly_id:
        raise ValueError("Stored overset assembly identity changed.")
    specifications = []
    for stored in recipe.specifications:
        if type(stored) is not FiniteVolumeOversetPartSpecArchiveRecipe:
            raise TypeError("Stored overset specification lacks its canonical recipe.")
        renewed = stored._replace(
            wall=restore_model_archive_value(stored.wall),
            boundary=restore_model_archive_value(stored.boundary),
            excluded=restore_model_archive_value(stored.excluded),
        )
        specifications.append(_finite_volume_archive_overset_part_spec(renewed))
    policy = _finite_volume_archive_overset_policy(recipe.policy)
    sources = restore_model_archive_value(recipe.partition_sources)
    return OversetRegistration(
        assembly,
        tuple(specifications),
        policy,
        recipe.epoch,
        recipe.predecessor_id,
        recipe.connectivity_id,
        partition_priority=recipe.partition_priority,
        partition_sources=sources,
    )


def planar_motion_advance_recipe(
    monitor: Any,
    source: Any,
    coordinates: Any,
    advance: Any,
    /,
    *,
    boundary_residual: float,
    fixed_vertices: Any | None,
    numeric_version: str,
    adaptation_policy: Any | None,
    remesh_metric: Any | None,
    prior_transition: Any | None,
    source_transition: Any,
) -> PlanarMotionAdvanceArchiveRecipe:
    """Capture the actual operands of one accepted planar source translation."""
    import numpy as np

    from .._motion import MeshMotionAdvance, MeshMotionDecision, MeshMotionMonitor
    from .._motion_source import NativePlanarMotionSource

    if (
        adaptation_policy is not None
        or remesh_metric is not None
        or prior_transition is not None
        or type(monitor) is not MeshMotionMonitor
        or type(advance) is not MeshMotionAdvance
        or advance.decision is not MeshMotionDecision.ACCEPT_MOTION
        or not advance.accepted
        or type(advance.source_transition) is not NativePlanarMotionSource
        or type(source_transition) is not NativePlanarMotionSource
        or source_transition.transition_id != advance.source_transition.transition_id
        or advance.source_result_id != source.result_id
        or advance.source_mesh_id != source.mesh.mesh_id
        or monitor.reference.mesh_id != source.mesh.mesh_id
        or advance.result is None
        or advance.result.certification is None
        or advance.geometry_transition is None
        or advance.relocation is not None
        or advance.adaptation is not None
        or advance.material_transition is not None
        or monitor.policy.relocation_termination is not None
        or len(advance.assessments) != 1
        or float(boundary_residual) != advance.assessments[0].boundary_residual
        or not np.array_equal(
            np.asarray(coordinates), np.asarray(advance.result.mesh.coordinates)
        )
    ):
        raise ValueError("Planar motion archive requires its actual accepted proposal.")
    return PlanarMotionAdvanceArchiveRecipe(
        source_transition,
        monitor.policy,
        coordinates,
        float(boundary_residual),
        fixed_vertices,
        numeric_version,
        source.result_id,
        monitor.monitor_id,
        advance.advance_id,
        advance.result.result_id,
        advance.geometry_transition.transition_id,
        advance.result.certification.inputs.fidelity_witness,
    )


def restore_planar_motion_advance(
    recipe: PlanarMotionAdvanceArchiveRecipe, source: Any, /
) -> Any:
    """Rebuild the monitor and execute a retained translated source proposal."""
    import numpy as np

    from ...discretization._cell_geometry_validity import CellValidityPolicy
    from .._motion import (
        advance_mesh_motion,
        MeshMotionDecision,
        MeshMotionMonitor,
        MeshMotionMonitorPolicy,
    )
    from .._motion_source import NativePlanarMotionSource

    if type(recipe) is not PlanarMotionAdvanceArchiveRecipe:
        raise TypeError("Expected canonical planar motion inputs.")
    if source.result_id != recipe.source_result_id:
        raise ValueError("Planar motion source differs from the accepted predecessor.")
    stored = recipe.monitor_policy
    if (
        type(stored) is not MeshMotionMonitorPolicy
        or stored.relocation_termination is not None
    ):
        raise TypeError("Stored motion policy requires its canonical owner.")
    validity = CellValidityPolicy(
        relative_determinant_floor=stored.validity.relative_determinant_floor,
        relative_planarity_tolerance=stored.validity.relative_planarity_tolerance,
    )
    if validity.policy_id != stored.validity.policy_id:
        raise ValueError("Stored motion validity policy changed.")
    policy = MeshMotionMonitorPolicy(
        relocation_jacobian_ratio=stored.relocation_jacobian_ratio,
        remesh_jacobian_ratio=stored.remesh_jacobian_ratio,
        relocation_quality_ratio=stored.relocation_quality_ratio,
        remesh_quality_ratio=stored.remesh_quality_ratio,
        relocation_displacement_fraction=stored.relocation_displacement_fraction,
        remesh_displacement_fraction=stored.remesh_displacement_fraction,
        maximum_boundary_residual=stored.maximum_boundary_residual,
        relocation_objective=stored.relocation_objective,
        validity=validity,
        accept_valid_nonconverged_relocation=stored.accept_valid_nonconverged_relocation,
    )
    if policy.policy_id != stored.policy_id:
        raise ValueError("Stored motion monitor policy changed.")
    monitor = MeshMotionMonitor(source.mesh, policy=policy)
    if monitor.monitor_id != recipe.monitor_id:
        raise ValueError("Rebuilt motion monitor does not bind the predecessor.")
    transition = recipe.source_transition
    if type(transition) is NativePlanarMotionSourceArchiveRecipe:
        transition = restore_model_archive_value(transition)
    elif type(transition) is NativePlanarMotionSource:
        transition = NativePlanarMotionSource.from_stored_fields(transition)
    else:
        raise TypeError("Stored planar motion lost its source transition.")
    advance = advance_mesh_motion(
        monitor,
        source,
        np.asarray(recipe.proposal_coordinates),
        boundary_residual=recipe.boundary_residual,
        fixed_vertices=None
        if recipe.fixed_vertices is None
        else np.asarray(recipe.fixed_vertices),
        numeric_version=recipe.numeric_version,
        source_transition=transition,
    )
    if (
        advance.decision is not MeshMotionDecision.ACCEPT_MOTION
        or not advance.accepted
        or advance.advance_id != recipe.advance_id
        or advance.result is None
        or advance.result.result_id != recipe.target_result_id
        or advance.result.certification is None
        or advance.geometry_transition is None
        or advance.geometry_transition.transition_id != recipe.geometry_transition_id
        or not _same_model_content(
            advance.result.certification.inputs.fidelity_witness, recipe.fidelity_witness
        )
    ):
        raise ValueError("Replayed planar motion differs from its accepted advance.")
    return advance


def _restore_declarative_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    """Return a declarative replay recipe unchanged for its replay API."""
    return item


def _restore_native_planar_motion_source_recipe(
    item: Any, restore: RestoreContext, /
) -> Any:
    from .._motion_source import NativePlanarMotionSource

    source = restore(item.source)
    motion = NativePlanarMotionSource(source, item.translation)
    if (
        motion.transition_id != item.expected_transition_id
        or motion.successor.binding_id != item.expected_successor_binding_id
    ):
        raise ValueError("Stored planar source motion does not reproduce.")
    return motion


def register_archive_types() -> None:
    """Register overset and motion archive types."""
    from .._motion import MeshMotionMonitorPolicy

    _register_artifact_types(
        (
            ("phydrax.model.archive", NativePlanarMotionSourceArchiveRecipe),
            ("phydrax.model.archive", PlanarMotionAdvanceArchiveRecipe),
            ("phydrax.model.archive", OversetRegistrationArchiveRecipe),
            ("phydrax.meshing", MeshMotionMonitorPolicy),
        )
    )


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register overset and motion restore handlers."""
    register(OversetRegistrationArchiveRecipe, _restore_declarative_recipe)
    register(
        NativePlanarMotionSourceArchiveRecipe,
        _restore_native_planar_motion_source_recipe,
    )
