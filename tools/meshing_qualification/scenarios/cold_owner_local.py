from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import (
    Any,
    assert_never,
    Callable,
    get_args,
    Literal,
    NamedTuple,
    TYPE_CHECKING,
)

import numpy as np


if TYPE_CHECKING:
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.equations import MaterialTransaction
    from phydrax.execution import ExecutionGroup
    from phydrax.graph._partition import GraphPartitionPlan
    from phydrax.lifecycle import Composition
    from phydrax.meshing._assembly import MeshAssembly, MeshPartManifest
    from phydrax.meshing._contracts import SurfaceMeshingSpec
    from phydrax.meshing._device_adaptation import OwnerLocalPeriodicAdaptiveResult
    from phydrax.meshing._distribution import OwnerLocalGraphMigrationEvidence
    from phydrax.solver._finite_element_adaptivity import (
        FiniteElementOwnerLocalTopologyResult,
        FiniteElementRepartitionResult,
    )
    from phydrax.solver._finite_element_schedule import (
        FiniteElementAcceptedState,
        FiniteElementRestartManifest,
    )

_FalseTransferClaim = Literal["stencil", "measures"]


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_AXIS_NAME = "cold_owner_local_fe"
# The base periodic Delaunay mesh of the eight input points has quotient edge
# median ~0.377, so with the loose 0.8 relative p50 band [0.2 h, 1.8 h] the base
# mesh is size-compliant (and adaptation is a no-op) unless h < 0.21. Both
# profiles target sizes below that, so the adaptation really changes topology.
_PROFILE_PARAMETERS = {
    "routine": (
        "native-distributed-routine",
        0.2,
        "routine-periodic-generation-adaptation-repartition",
        (0.5, 0.5, 0.0),
    ),
    "larger": (
        "native-distributed-larger",
        0.14,
        "larger-periodic-generation-adaptation-repartition",
        (0.75, 0.25, 0.0),
    ),
}
_INPUT_FRACTIONAL_POINTS = np.asarray(
    (
        (0.11, 0.13),
        (0.58, 0.17),
        (0.31, 0.62),
        (0.84, 0.77),
        (0.21, 0.88),
        (0.73, 0.39),
        (0.44, 0.42),
        (0.92, 0.05),
    ),
    dtype=np.float64,
)
_INPUT_POINT_IDS = np.asarray((91, 4, 53, 17, 28, 61, 6, 43), dtype=np.int64)
_INPUT_POINT_OWNERS = np.asarray((0, 1, 0, 1, 0, 1, 0, 1), dtype=np.int32)
_CELL_BASIS = np.asarray(((1.2, 0.1), (0.35, 1.05)), dtype=np.float64)


def _nested_periodic_cone(
    parent_vertex_ids: tuple[int, int, int],
    child_vertex_ids: tuple[int, int, int],
    parent_lift: tuple[tuple[Fraction, Fraction], ...],
    child_lift: tuple[tuple[Fraction, Fraction], ...],
    stencil: Any,
    /,
) -> tuple[
    tuple[tuple[Fraction, Fraction, Fraction], ...],
    tuple[tuple[Fraction, Fraction, Fraction], ...],
    tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...],
]:
    """Build nested cones from exact, consistently lifted periodic triangles.

    The last vertex of each cone is the common apex (0, 0, 1).  Rows of
    the returned matrix interpolate parent tetrahedron corners to child corners.
    Requiring the exact stencil action to reproduce the supplied lifted
    coordinates rejects quotient IDs used with an inconsistent winding.
    """
    from phydrax.discretization._exact_algebraic_geometry import rational_coefficient
    from phydrax.meshing._lineage import VertexInterpolationStencil

    if not isinstance(stencil, VertexInterpolationStencil):
        raise TypeError("Nested periodic cones require an exact vertex stencil.")
    if (
        len(parent_vertex_ids) != 3
        or len(child_vertex_ids) != 3
        or len(set(parent_vertex_ids)) != 3
        or len(set(child_vertex_ids)) != 3
        or len(parent_lift) != 3
        or len(child_lift) != 3
        or any(len(point) != 2 for point in (*parent_lift, *child_lift))
        or any(
            not isinstance(value, Fraction)
            for point in (*parent_lift, *child_lift)
            for value in point
        )
    ):
        raise ValueError("Cone triangles require three distinct IDs and exact 2-D lifts.")
    target_ids = np.asarray(stencil.target_global_ids, dtype=np.int64)
    source_ids = np.asarray(stencil.source_global_ids, dtype=np.int64)
    valid = np.asarray(stencil.valid, dtype=np.bool_)
    target_rows = {int(identifier): row for row, identifier in enumerate(target_ids)}
    parent_rows = {
        int(identifier): row for row, identifier in enumerate(parent_vertex_ids)
    }
    zero, one = Fraction(0), Fraction(1)
    weights: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for identifier, expected_point in zip(child_vertex_ids, child_lift, strict=True):
        if int(identifier) not in target_rows:
            raise ValueError("Child vertex is absent from the exact periodic stencil.")
        row = target_rows[int(identifier)]
        barycentric = [zero, zero, zero]
        for source, is_valid, coefficient in zip(
            source_ids[row], valid[row], stencil.exact_weights[row], strict=True
        ):
            if not is_valid or coefficient == 0:
                continue
            parent_row = parent_rows.get(int(source))
            if parent_row is None:
                raise ValueError("Child stencil references a vertex outside its parent.")
            barycentric[parent_row] += rational_coefficient(
                coefficient, role="Nested periodic cone stencil weight"
            )
        if sum(barycentric, zero) != one or any(value < 0 for value in barycentric):
            raise ValueError("Child vertex is not in the parent triangle.")
        reconstructed = tuple(
            sum(
                (barycentric[index] * parent_lift[index][axis] for index in range(3)),
                zero,
            )
            for axis in range(2)
        )
        if reconstructed != expected_point:
            raise ValueError("Child stencil and exact periodic lift disagree.")
        weights.append((barycentric[0], barycentric[1], barycentric[2], zero))

    def signed_area(points: tuple[tuple[Fraction, Fraction], ...]) -> Fraction:
        return (points[1][0] - points[0][0]) * (points[2][1] - points[0][1]) - (
            points[1][1] - points[0][1]
        ) * (points[2][0] - points[0][0])

    if signed_area(parent_lift) == 0 or signed_area(child_lift) == 0:
        raise ValueError("Nested periodic cones require nondegenerate triangles.")
    apex = (zero, zero, one)
    parent = tuple((x, y, zero) for x, y in parent_lift) + (apex,)
    child = tuple((x, y, zero) for x, y in child_lift) + (apex,)
    return parent, child, (*weights, (zero, zero, zero, one))


def _periodic_cone_triangles(view: Any, /) -> dict[int, tuple[Any, Any]]:
    """Return cell IDs mapped to exact lifted vertex IDs and coordinates."""
    identifiers = np.asarray(view.cell_ids, dtype=np.int64)
    if not identifiers.size:
        return {}
    exact = view.exact_vertex_coordinates
    if exact is None or len(view.blocks) != 1 or view.blocks[0].cell_kind != "triangle":
        raise ValueError("Cone transfer requires exact owner-local triangle geometry.")
    block = view.blocks[0]
    vertex_ids = np.asarray(view.vertex_ids, dtype=np.int64)
    vertices = np.asarray(block.vertices, dtype=np.int64)
    cell_ids = np.asarray(block.cell_ids, dtype=np.int64)
    if (
        vertices.shape != (cell_ids.size, 3)
        or not np.all(np.asarray(block.vertex_valid, dtype=np.bool_))
        or len(exact) != vertex_ids.size
        or np.any(vertices < 0)
        or np.any(vertices >= vertex_ids.size)
        or len(set(map(int, cell_ids))) != cell_ids.size
    ):
        raise ValueError("Cone transfer found invalid compact triangle rows.")
    return {
        int(cell_id): (
            tuple(int(vertex_ids[row]) for row in rows),
            tuple(tuple(exact[row]) for row in rows),
        )
        for cell_id, rows in zip(cell_ids, vertices, strict=True)
    }


def _transfer_periodic_cone_kinematics(
    source_local_values: Any, field_layout: Any, adaptive_result: Any, action: Any, /
) -> np.ndarray:
    """Transfer discontinuous tetrahedral corner values along exact cell lineage."""
    from phydrax.meshing._distribution import _owner_group_fail_if_any
    from phydrax.meshing._lineage import EntityLineageKind

    del field_layout
    context = action.repartition
    parent_ids: list[int] = []
    matrices: list[np.ndarray] = []
    error = None
    try:
        values = np.asarray(source_local_values)
        if values.ndim != 3 or values.shape[1:] != (4, 3):
            raise ValueError("Cone kinematic rows must have shape (cells, 4, 3).")
        target_keys = np.asarray(action.target_ownership.dof_keys, dtype=np.int64)
        if (
            target_keys.ndim != 2
            or target_keys.shape[1] != 3
            or (
                target_keys.size
                and (np.any(target_keys[:, 0] != 2) or np.any(target_keys[:, 2] != 0))
            )
        ):
            raise ValueError("Cone kinematics require owned P0 cell keys.")
        source_cells = _periodic_cone_triangles(context.source_geometry_view)
        target_cells = _periodic_cone_triangles(context.target_geometry_view)
        if adaptive_result is None and target_keys.size:
            raise ValueError("Nonempty cone transfer requires adaptive lineage.")
        lineage = None if adaptive_result is None else adaptive_result.lineage
        stencil = None if adaptive_result is None else adaptive_result.vertex_stencil
        parents: dict[int, int] = {}
        if lineage is not None:
            cells = lineage.entity_lineage(2)
            for source, target, kind in zip(
                np.asarray(cells.source_global_ids, dtype=np.int64),
                np.asarray(cells.target_global_ids, dtype=np.int64),
                np.asarray(cells.relation_kinds, dtype=np.int32),
                strict=True,
            ):
                if (
                    int(kind)
                    not in (
                        int(EntityLineageKind.PRESERVED),
                        int(EntityLineageKind.REFINED_FROM),
                    )
                    or int(target) in parents
                ):
                    raise ValueError("Cone transfer requires one nested parent per cell.")
                parents[int(target)] = int(source)
        for key in target_keys:
            child_id = int(key[1])
            parent_id = parents[child_id]
            parent_vertex_ids, parent_lift = source_cells[parent_id]
            child_vertex_ids, child_lift = target_cells[child_id]
            _, _, interpolation = _nested_periodic_cone(
                parent_vertex_ids, child_vertex_ids, parent_lift, child_lift, stencil
            )
            parent_ids.append(parent_id)
            matrices.append(np.asarray(interpolation, dtype=np.float64))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    _owner_group_fail_if_any(
        error,
        context.execution_group,
        f"{context.axis_name}_cone_preflight",
        "periodic cone kinematic transfer",
    )
    keys = np.zeros((len(parent_ids), 3), dtype=np.int64)
    keys[:, 0] = 2
    keys[:, 1] = parent_ids
    parent_values = np.asarray(
        action.request_source_rows(keys, axis_name=f"{context.axis_name}_cone_parents")
    )
    if not parent_ids:
        return np.empty((0, 4, 3), dtype=np.asarray(source_local_values).dtype)
    return np.einsum("nij,njk->nik", np.asarray(matrices), parent_values)


def _refine_periodic_cone_materials(materials: Any, lineage: Any, context: Any, /) -> Any:
    """Restrict constant tetrahedron J2 history to its refined child cones."""
    from phydrax.equations import MaterialState, MaterialTransaction
    from phydrax.meshing._distribution import _owner_group_fail_if_any
    from phydrax.meshing._lineage import EntityLineageKind

    error = None
    candidate = None
    try:
        plan = context.target_material_plan
        if plan is None or plan.ownership is None:
            raise ValueError("Cone refinement requires an owned target material plan.")
        source = {}
        for state in materials.states:
            cell_id = state.site_id.cell_id
            if cell_id is None or cell_id in source:
                raise ValueError("Cone source sites must identify distinct cells.")
            source[cell_id] = state
        parents: dict[int, int] = {}
        if lineage is not None:
            cells = lineage.entity_lineage(2)
            for parent, child, kind in zip(
                np.asarray(cells.source_global_ids, dtype=np.int64),
                np.asarray(cells.target_global_ids, dtype=np.int64),
                np.asarray(cells.relation_kinds, dtype=np.int32),
                strict=True,
            ):
                if (
                    int(kind)
                    not in (
                        int(EntityLineageKind.PRESERVED),
                        int(EntityLineageKind.REFINED_FROM),
                    )
                    or int(child) in parents
                ):
                    raise ValueError(
                        "Cone J2 refinement requires a unique nested parent."
                    )
                parents[int(child)] = int(parent)
        states = []
        for site in plan.site_ids:
            if site.cell_id is None:
                raise ValueError("Cone target sites must identify their cells.")
            old = source[parents[site.cell_id]]
            states.append(
                MaterialState(
                    site,
                    old.model_id,
                    old.committed,
                    trial=old.trial,
                    state_version=old.state_version,
                )
            )
        candidate = MaterialTransaction(
            states, ownership=plan.ownership, owner_rank=plan.owner_rank
        )
        plan.validate(candidate)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    _owner_group_fail_if_any(
        error,
        context.execution_group,
        f"{context.axis_name}_cone_material_refine",
        "cone material refinement",
    )
    if candidate is None:
        raise ValueError("Cone material refinement produced no transaction.")
    return candidate


def _advance_periodic_cone(
    vertices: Any,
    displacement: Any,
    velocity: Any,
    acceleration: Any,
    material_state: Any,
    time: float,
    step: int,
    state_version: int,
    step_size: float,
    /,
    *,
    pending_increment: Any = None,
    workset: Any = None,
) -> Any:
    """Advance one physical cone with an operation-scoped native FE program."""
    from .cold_fe_cone_physics import ConePhysicalWorkset

    selected = ConePhysicalWorkset() if workset is None else workset
    return selected.advance(
        vertices,
        displacement,
        velocity,
        acceleration,
        material_state,
        time,
        step,
        state_version,
        step_size,
        pending_increment=pending_increment,
    )


def _source_graph_partition_plan(profile: str, /) -> Any:
    from phydrax.graph._partition import GraphPartitionPlan

    try:
        shares = _PROFILE_PARAMETERS[profile][3]
    except KeyError as error:
        raise ValueError(f"Unknown owner-local FE source profile {profile!r}.") from error
    return GraphPartitionPlan(
        3,
        target_shares=np.asarray(shares, dtype=np.float64),
        maximum_imbalance=1.5,
        require_nonempty=False,
        refinement_passes=4,
    )


def _current_group() -> tuple[Any, int]:
    import jax

    from phydrax._execution_resources import ExecutionGroupSpec
    from phydrax._execution_runtime import ExecutionGroup

    ranks = (0, 1, 2)
    device_by_process: dict[int, Any] = {}
    for device in sorted(
        jax.devices(), key=lambda value: (value.process_index, value.id)
    ):
        device_by_process.setdefault(device.process_index, device)
    if jax.process_count() != 3 or tuple(device_by_process) != ranks:
        raise RuntimeError(
            "Owner-local FE qualification requires three real CPU process owners."
        )
    rank = jax.process_index()
    devices = tuple(device_by_process[process] for process in ranks)
    group = ExecutionGroup(
        ExecutionGroupSpec(
            "native-cold-owner-local-fe",
            ranks,
            tuple((device.process_index, device.id) for device in devices),
            mesh_axes=((_AXIS_NAME, 3),),
        ),
        devices,
    )
    return group, rank


def _target_graph_partition_plan() -> Any:
    from phydrax.graph._partition import GraphPartitionPlan

    return GraphPartitionPlan(
        3,
        target_shares=np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        maximum_imbalance=1.0,
        require_nonempty=False,
        refinement_passes=1,
    )


def _source_and_specification(
    group: Any,
    profile: str,
    authored_source: Any | None = None,
    graph_partition_plan: Any | None = None,
    authored_specification: Any | None = None,
    *,
    include_size_controls: bool = True,
) -> tuple[Any, Any]:
    import jax

    import phydrax as phx
    from phydrax.discretization._periodic_cell import PeriodicCell
    from phydrax.graph._partition import GraphPartitionPlan
    from phydrax.meshing._contracts import (
        CellFamilyPolicy,
        CellMeshingTarget,
        SizeCompliancePolicy,
        SurfaceMeshingSpec,
    )
    from phydrax.meshing._periodic import PeriodicPointOrbits
    from phydrax.meshing._scope import MeshingEntityKind, MeshingScope
    from phydrax.meshing._sizing import SizeControlStrength, UniformSizeControl
    from phydrax.meshing.providers._native_options import NativeMeshingOptions
    from phydrax.meshing.providers._native_periodic import (
        NativePeriodicSource,
        prepare_native_periodic,
    )

    try:
        expected_source_id, size, _, _ = _PROFILE_PARAMETERS[profile]
    except KeyError as error:
        raise ValueError(f"Unknown owner-local FE source profile {profile!r}.") from error
    expected_source_revision = f"{expected_source_id}-revision-1"
    point_owners = _INPUT_POINT_OWNERS
    local_rows = point_owners == jax.process_index()
    cell = PeriodicCell(_CELL_BASIS)
    if authored_source is None:
        source = NativePeriodicSource(
            PeriodicPointOrbits(
                cell,
                np.asarray(
                    cell.cartesian(_INPUT_FRACTIONAL_POINTS[local_rows]),
                    dtype=np.float64,
                ),
                _INPUT_POINT_IDS[local_rows],
            ),
            expected_source_id,
            expected_source_revision,
            point_owner_ranks=point_owners[local_rows],
        )
    else:
        if not isinstance(authored_source, NativePeriodicSource):
            raise TypeError(
                "Cold FE archive did not restore a NativePeriodicSource root."
            )
        source = authored_source
    if (
        source.source_id != expected_source_id
        or source.source_revision != expected_source_revision
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.domain.cell.cell_id != cell.cell_id
        or source.point_owner_ranks is None
    ):
        raise ValueError("Cold FE replay changed its exact authored periodic source.")
    expected_ids = _INPUT_POINT_IDS[local_rows]
    expected_order = np.argsort(expected_ids, kind="stable")
    source_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    source_order = np.argsort(source_ids, kind="stable")
    expected_points = np.asarray(
        cell.cartesian(_INPUT_FRACTIONAL_POINTS[local_rows]), dtype=np.float64
    )[expected_order]
    source_points = np.asarray(source.domain.points, dtype=np.float64)[source_order]
    expected_owners = point_owners[local_rows][expected_order]
    source_owners = np.asarray(source.point_owner_ranks, dtype=np.int32)[source_order]
    if (
        not np.array_equal(source_ids[source_order], expected_ids[expected_order])
        or not np.array_equal(source_points, expected_points)
        or not np.array_equal(source_owners, expected_owners)
    ):
        raise ValueError(
            "Cold FE artifact differs from its authored source IDs, points, or owners."
        )
    scope = MeshingScope(
        source.source_id,
        source.source_revision,
        MeshingEntityKind.GEOMETRY,
        2,
        source.scope_entity_set_id(2),
        source.scope_entity_ids(2),
    )
    if authored_specification is None:
        specification = SurfaceMeshingSpec(
            CellMeshingTarget(2, 2, CellFamilyPolicy(required=("triangle",))),
            scope,
            size_controls=(
                (UniformSizeControl(scope, size, strength=SizeControlStrength.SOFT),)
                if include_size_controls
                else ()
            ),
            size_compliance=SizeCompliancePolicy(
                relative_tolerance=0.8,
                target_statistics=("p50",),
            ),
        )
    else:
        if not isinstance(authored_specification, SurfaceMeshingSpec):
            raise TypeError(
                "Cold FE archive did not restore its typed surface specification."
            )
        specification = authored_specification
        if (
            specification.scope.source_id != source.source_id
            or specification.scope.source_revision != source.source_revision
            or specification.scope.entity_set_id != source.scope_entity_set_id(2)
            or not np.array_equal(
                np.sort(np.asarray(specification.scope.entity_ids, dtype=np.int64)),
                np.sort(np.asarray(source.scope_entity_ids(2), dtype=np.int64)),
            )
        ):
            raise ValueError(
                "Archived surface specification is stale for the exact periodic source."
            )
    if bool(specification.size_controls) != include_size_controls:
        raise ValueError(
            "Archived periodic specification changed its base/adaptation role."
        )
    if graph_partition_plan is not None and not isinstance(
        graph_partition_plan, GraphPartitionPlan
    ):
        raise TypeError(
            "graph_partition_plan must be the exact archived GraphPartitionPlan."
        )
    plan = prepare_native_periodic(
        source,
        specification,
        NativeMeshingOptions("periodic_delaunay"),
        phx.SpatialCoordinateContract.si(),
    )
    assembly = (
        plan.execute(execution_group=group)
        if graph_partition_plan is None
        else plan.execute(
            execution_group=group,
            graph_partition_plan=graph_partition_plan,
        )
    )
    return assembly, specification


def _owner_local_views(
    group: Any,
    profile: str,
    authored_source: Any | None = None,
    authored_specification: Any | None = None,
    authored_adaptation_specification: Any | None = None,
    source_graph_plan: Any | None = None,
    target_graph_plan: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    import jax

    import phydrax as phx
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.graph._partition import GraphPartitionPlan
    from phydrax.meshing._device_adaptation import OwnerLocalPeriodicAdaptiveResult
    from phydrax.meshing._distribution import OwnerLocalGraphPartitionEvidence
    from phydrax.meshing.providers._native_periodic import (
        _repartition_owner_local_periodic_assembly,
    )

    source_graph_plan = (
        _source_graph_partition_plan(profile)
        if source_graph_plan is None
        else source_graph_plan
    )
    if not isinstance(source_graph_plan, GraphPartitionPlan):
        raise TypeError("The archived source graph request is not GraphPartitionPlan.")
    source_assembly, specification = _source_and_specification(
        group,
        profile,
        authored_source,
        source_graph_plan,
        authored_specification,
        include_size_controls=False,
    )
    source_view = source_assembly.parts[0].carrier
    if not isinstance(source_view, OwnerLocalCellGeometry):
        raise TypeError(
            "Native periodic production did not return a compact source view."
        )
    if authored_source is None:
        authored_source = source_view.source_value
    if authored_source is None or source_view.source_value is not authored_source:
        raise ValueError(
            "The base FE view did not retain the exact authored source object."
        )
    adaptation_assembly, adaptation_specification = _source_and_specification(
        group,
        profile,
        authored_source,
        source_graph_plan,
        authored_adaptation_specification,
        include_size_controls=True,
    )
    target_graph_plan = (
        _target_graph_partition_plan() if target_graph_plan is None else target_graph_plan
    )
    if not isinstance(target_graph_plan, GraphPartitionPlan):
        raise TypeError("The archived repartition request is not GraphPartitionPlan.")
    adaptation_view = adaptation_assembly.parts[0].carrier
    if (
        not isinstance(adaptation_view, OwnerLocalCellGeometry)
        or adaptation_view.source_value is not source_view.source_value
    ):
        raise TypeError(
            "Periodic adaptation did not retain the exact authored source object."
        )
    pre_graph_adaptive_result = adaptation_view.adaptive_result
    if (
        not isinstance(pre_graph_adaptive_result, OwnerLocalPeriodicAdaptiveResult)
        or pre_graph_adaptive_result.source_topology_id != source_view.source_topology_id
        or pre_graph_adaptive_result.target_topology_id
        != adaptation_view.source_topology_id
        or pre_graph_adaptive_result.specification_id
        != adaptation_specification.specification_id
    ):
        raise RuntimeError(
            "The periodic adaptation does not connect the archived base mesh to its exact target."
        )
    local_rank = group.spec.process_indices.index(jax.process_index())
    _, adaptation_compiled, _, _ = _compile_owner_local_problem(
        adaptation_view, group, local_rank
    )
    graph_evidence = phx.solver.partition_owner_local_finite_element_graph(
        adaptation_view,
        adaptation_compiled,
        target_graph_plan,
        group,
        axis_name=f"{_AXIS_NAME}_{profile}_fe_graph",
    )
    if not isinstance(graph_evidence, OwnerLocalGraphPartitionEvidence):
        raise TypeError(
            "FE-weighted periodic graph partition returned no typed evidence."
        )
    target_assembly = _repartition_owner_local_periodic_assembly(
        adaptation_assembly,
        graph_evidence,
        group,
        current_specification=adaptation_specification,
        graph_partition_plan=target_graph_plan,
        axis_name=f"{_AXIS_NAME}_{profile}_geometry",
    )
    target_view = target_assembly.parts[0].carrier
    if not isinstance(target_view, OwnerLocalCellGeometry):
        raise TypeError(
            "Native FE-weighted graph repartition did not return a compact target view."
        )
    if target_view.source_value is not source_view.source_value:
        raise TypeError(
            "FE-weighted graph target changed the retained periodic source root."
        )
    target_adaptive_result = target_view.adaptive_result
    if (
        not isinstance(target_adaptive_result, OwnerLocalPeriodicAdaptiveResult)
        or target_adaptive_result.source_topology_id
        != pre_graph_adaptive_result.source_topology_id
        or target_adaptive_result.target_topology_id
        != pre_graph_adaptive_result.target_topology_id
        or target_adaptive_result.specification_id
        != pre_graph_adaptive_result.specification_id
        or target_adaptive_result.transition_id != pre_graph_adaptive_result.transition_id
        or target_adaptive_result.source_distribution_id != source_view.distribution_id
        or target_adaptive_result.target_distribution_id != target_view.distribution_id
        or target_adaptive_result.target_owner_directory_id != target_view.distribution_id
        or target_adaptive_result.target_part_id != target_view.part_id
        or target_adaptive_result.target_owner_rank != target_view.owner_rank
        or target_adaptive_result.target_local_view_id != target_view.local_view_id
        or (
            None
            if target_adaptive_result.vertex_stencil is None
            else target_adaptive_result.vertex_stencil.stencil_id
        )
        != (
            None
            if pre_graph_adaptive_result.vertex_stencil is None
            else pre_graph_adaptive_result.vertex_stencil.stencil_id
        )
        or (
            None
            if target_adaptive_result.lineage is None
            else target_adaptive_result.lineage.lineage_id
        )
        != (
            None
            if pre_graph_adaptive_result.lineage is None
            else pre_graph_adaptive_result.lineage.lineage_id
        )
        or (
            None
            if target_adaptive_result.vertex_transfer is None
            else target_adaptive_result.vertex_transfer.transfer_id
        )
        != (
            None
            if pre_graph_adaptive_result.vertex_transfer is None
            else pre_graph_adaptive_result.vertex_transfer.transfer_id
        )
    ):
        raise RuntimeError(
            "Graph repartition did not rebind the exact periodic adaptation ancestry to its target view."
        )
    if target_view.graph_migration_evidence is None:
        raise RuntimeError("Current target view omitted graph migration evidence.")
    source_view.reconstruct_local_geometry()
    adaptation_view.reconstruct_local_geometry()
    target_view.reconstruct_local_geometry()
    return (
        source_assembly,
        adaptation_assembly,
        target_assembly,
        source_view,
        adaptation_view,
        target_view,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
        graph_evidence,
        target_adaptive_result,
        pre_graph_adaptive_result,
    )


def _compile_owner_local_problem(
    view: Any, group: Any, local_rank: int, /
) -> tuple[Any, Any, tuple[Any, ...], tuple[Any, ...]]:
    import jax.numpy as jnp

    import phydrax as phx
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.discretization.fem._distributed import finite_element_dof_identity_plan
    from phydrax.discretization.fem._generic import FiniteElementDiscretization

    if not isinstance(view, OwnerLocalCellGeometry):
        raise TypeError("Owner-local FE compilation requires OwnerLocalCellGeometry.")
    source_value = view.source_value
    source_authority = view.source_geometry_authority
    if (
        source_value is None
        or source_authority is None
        or getattr(source_value, "source_id", None) != view.source_id
        or getattr(source_value, "source_revision", None) != view.source_revision
        or getattr(source_authority, "source_id", None) != view.source_id
        or getattr(source_authority, "source_revision", None) != view.source_revision
    ):
        raise ValueError("Compact FE view lost its source value or geometry authority.")
    if not np.asarray(view.cell_ids).size:
        # A real empty owner has no resident cells to scope; it must not
        # retain stray vertex rows either.
        if np.asarray(view.vertex_ids).size:
            raise ValueError("An empty compact FE owner retained vertex rows.")
    else:
        cell_scope = view.scope(view.topological_dimension, view.cell_ids)
        if not np.array_equal(
            np.sort(np.asarray(cell_scope.entity_ids, dtype=np.int64)),
            np.sort(np.asarray(view.cell_ids, dtype=np.int64)),
        ):
            raise ValueError(
                "Compact FE view scope changed its locally resident cell IDs."
            )
    mesh, coordinate_spec = view.reconstruct_local_geometry()
    if mesh is None:
        # An empty owner carries no blocks; the periodic Delaunay producer names
        # its single simplex block "periodic" on every owner.
        if view.topological_dimension != 2:
            raise ValueError("The periodic FE scenario expects triangle cells.")
        authority = phx.discretization.EmptyLocalCellMeshAuthority(
            view.source_topology_id,
            view.source_geometry_id,
            view.distribution_id,
            group.spec.group_id,
            local_rank,
            view.owner_directory_data.part_count,
            view.blocks[0].name if view.blocks else "periodic",
            view.blocks[0].cell_kind if view.blocks else "triangle",
            view.topological_dimension,
            view.coordinates.shape[1],
        )
        mesh = phx.discretization.CellMesh.empty_local(authority)
    local_cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    if not np.array_equal(local_cell_ids, np.asarray(view.cell_ids, dtype=np.int64)):
        raise ValueError("FE carrier rows differ from the accepted owner-local view.")
    if local_cell_ids.size and not np.array_equal(
        np.sort(np.asarray(cell_scope.entity_ids, dtype=np.int64)),
        np.sort(local_cell_ids),
    ):
        raise ValueError(
            "Source-bound FE scope differs from the reconstructed local mesh."
        )
    field_specs = (
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
        phx.discretization.FiniteElementFieldSpec(
            "content", phx.discretization.discontinuous_element("triangle", 0)
        ),
    )
    plan = (
        phx.discretization.FiniteElementPlan(
            mesh, field_specs, coordinate_spec=coordinate_spec
        )
        if coordinate_spec is not None
        else phx.discretization.FiniteElementPlan(mesh, field_specs)
    )
    discretization = plan.prepare()
    if not isinstance(discretization, FiniteElementDiscretization):
        raise TypeError(
            "Owner-local FE plan did not prepare a finite-element discretization."
        )
    periodic_cell = getattr(getattr(source_value, "domain", None), "cell", None)
    if periodic_cell is None:
        raise TypeError("Owner-local P0 source requires its exact periodic lattice.")
    lattice_origin = np.asarray(periodic_cell.origin, dtype=np.float64)
    inverse_vectors = np.asarray(periodic_cell.inverse_vectors, dtype=np.float64)
    if (
        lattice_origin.shape != (2,)
        or inverse_vectors.shape != (2, 2)
        or not np.all(np.isfinite(lattice_origin))
        or not np.all(np.isfinite(inverse_vectors))
    ):
        raise ValueError("The periodic P0 source lattice has invalid coordinates.")

    def periodic_content_source(points: Any, args: object) -> Any:
        del args
        fractional = (jnp.asarray(points) - jnp.asarray(lattice_origin)) @ jnp.asarray(
            inverse_vectors
        )
        return jnp.sin(2.0 * jnp.pi * (fractional[..., 0] + 2.0 * fractional[..., 1]))

    # Action rules are keyed by mesh block name; the periodic producer names its
    # simplex block "periodic", so key every resident block explicitly.
    content_rule = phx.integration.ReferenceTriangleRule(
        phx.integration.GaussLegendreRule(20)
    )
    content_rules = {block.name: content_rule for block in mesh.blocks}
    content_coefficient = phx.equations.coefficient(
        periodic_content_source,
        coefficient_id=(
            f"periodic-p0-sine:{view.source_id}:{view.source_revision}:"
            f"{periodic_cell.cell_id}"
        ),
    )
    form = phx.equations.FiniteElementForm(
        "cold-owner-local-positive-mass-source",
        ("u", "content"),
        (
            phx.equations.MassAction("u", action_id="periodic-p1-mass"),
            phx.equations.SourceAction("u", 1.0, action_id="periodic-p1-unit-source"),
            phx.equations.MassAction(
                "content",
                action_id="periodic-p0-mass",
                rules=content_rules,
            ),
            phx.equations.SourceAction(
                "content",
                content_coefficient,
                action_id="periodic-p0-sine-source",
                rules=content_rules,
            ),
        ),
    )
    compiled = phx.equations.compile_finite_element_problem(form, discretization)
    layouts = (
        phx.solver.FiniteElementAcceptedFieldLayout(
            field_specs[0],
            transfer_semantics=phx.solver.FiniteElementFieldTransferSemantics.NONCONSERVATIVE_INTERPOLATION,
        ),
        phx.solver.FiniteElementAcceptedFieldLayout(
            field_specs[1],
            transfer_semantics=phx.solver.FiniteElementFieldTransferSemantics.CONSERVATIVE_CELL_AVERAGE,
        ),
    )
    identities = tuple(
        finite_element_dof_identity_plan(
            discretization,
            index,
            field_layout_id=layout.layout_id,
            distribution_id=view.distribution_id,
            topology_id=view.source_topology_id,
            geometry_id=view.source_geometry_id,
            local_rank=local_rank,
            part_count=view.owner_directory_data.part_count,
            cell_ids=view.cell_ids,
            cell_owner_ranks=view.cell_owner_ranks,
            vertex_ids=view.vertex_ids,
            vertex_owner_ranks=view.vertex_owner_ranks,
        )
        for index, layout in enumerate(layouts)
    )
    return discretization, compiled, identities, layouts


def _periodic_p0_content_values(view: Any, discretization: Any, /) -> np.ndarray:
    from phydrax.discretization._view_support import OwnerLocalCellGeometry

    if not isinstance(view, OwnerLocalCellGeometry):
        raise TypeError("Periodic P0 content requires an owner-local cell view.")
    if not np.asarray(view.cell_ids).size:
        # An empty owner carries no blocks and no P0 rows.
        if view.blocks or int(discretization.dof_maps[1].global_dof_count):
            raise ValueError("An empty periodic owner retained P0 blocks or rows.")
        return np.empty((0,), dtype=np.float64)
    if (
        len(view.blocks) != 1
        or view.blocks[0].cell_kind != "triangle"
        or view.source_value is None
        or not hasattr(view.source_value.domain, "cell")
    ):
        raise TypeError(
            "Periodic P0 content requires one native periodic triangle block."
        )
    block = view.blocks[0]
    cell_ids = np.asarray(view.cell_ids, dtype=np.int64)
    block_cell_ids = np.asarray(block.cell_ids, dtype=np.int64)
    vertices = np.asarray(block.vertices, dtype=np.int64)
    valid = np.asarray(block.vertex_valid, dtype=np.bool_)
    coordinates = np.asarray(view.vertex_coordinates, dtype=np.float64)
    shifts = (
        None
        if block.cell_vertex_shifts is None
        else np.asarray(block.cell_vertex_shifts, dtype=np.int64)
    )
    periodic_cell = view.source_value.domain.cell
    basis = np.asarray(periodic_cell.vectors, dtype=np.float64)
    origin = np.asarray(periodic_cell.origin, dtype=np.float64)
    if (
        not np.array_equal(block_cell_ids, cell_ids)
        or vertices.shape != (cell_ids.size, 3)
        or valid.shape != vertices.shape
        or not np.all(valid)
        or np.any(vertices < 0)
        or np.any(vertices >= coordinates.shape[0])
        or coordinates.shape[1] != 2
        or shifts is None
        or shifts.shape != (cell_ids.size, 3, 2)
        or basis.shape != (2, 2)
        or origin.shape != (2,)
        or not np.all(np.isfinite(basis))
        or not np.all(np.isfinite(origin))
    ):
        raise ValueError(
            "Periodic P0 cell rows differ from the compact triangle geometry."
        )
    # Compact vertex rows are lifted images: each cell vertex is its orbit root
    # displaced by the cell's vertex shift. Recover the roots independently:
    # authored-site roots lie in the fundamental cell, and every image of one
    # orbit (an adapted vertex root may lie outside it) recovers the same root.
    fractional_vertices = (coordinates[vertices] - origin) @ np.linalg.inv(basis)
    representatives = fractional_vertices - shifts
    vertex_roots = np.asarray(view.vertex_source_ids, dtype=np.int64)
    if vertex_roots.shape != (coordinates.shape[0],):
        raise ValueError("Periodic P0 vertex rows lost their orbit roots.")
    cell_roots = vertex_roots[vertices].reshape(-1)
    flat_representatives = representatives.reshape(-1, 2)
    authored_roots = np.isin(cell_roots, _INPUT_POINT_IDS)
    root_order = np.argsort(cell_roots, kind="stable")
    sorted_roots = cell_roots[root_order]
    sorted_representatives = flat_representatives[root_order]
    first_rows = np.searchsorted(sorted_roots, sorted_roots, side="left")
    if (
        np.any(flat_representatives[authored_roots] < -1.0e-12)
        or np.any(flat_representatives[authored_roots] >= 1.0 + 1.0e-12)
        or np.any(
            np.abs(sorted_representatives - sorted_representatives[first_rows]) > 1.0e-12
        )
    ):
        raise ValueError(
            "Periodic P0 lifted vertex rows disagree with their cell vertex shifts."
        )
    nodes, weights = np.polynomial.legendre.leggauss(20)
    unit_nodes = 0.5 * (nodes + 1.0)
    unit_weights = 0.5 * weights
    cell_values = np.zeros((cell_ids.size,), dtype=np.float64)
    for s, weight_s in zip(unit_nodes, unit_weights, strict=True):
        for t, weight_t in zip(unit_nodes, unit_weights, strict=True):
            points = (
                fractional_vertices[:, 0]
                + s * (fractional_vertices[:, 1] - fractional_vertices[:, 0])
                + (1.0 - s) * t * (fractional_vertices[:, 2] - fractional_vertices[:, 0])
            )
            cell_values += (
                2.0
                * weight_s
                * weight_t
                * (1.0 - s)
                * np.sin(2.0 * np.pi * (points[:, 0] + 2.0 * points[:, 1]))
            )
    cell_dofs = np.asarray(discretization.dof_maps[1].cell_dofs[0], dtype=np.int64)
    dof_count = int(discretization.dof_maps[1].global_dof_count)
    if (
        cell_dofs.shape != (cell_ids.size, 1)
        or np.unique(cell_dofs).size != cell_dofs.size
        or (cell_dofs.size and (cell_dofs.min() < 0 or cell_dofs.max() >= dof_count))
        or dof_count != cell_ids.size
    ):
        raise ValueError(
            "Periodic conservative P0 layout is not one owned average per cell."
        )
    values = np.empty((dof_count,), dtype=np.float64)
    values[cell_dofs[:, 0]] = cell_values
    if not np.all(np.isfinite(values)):
        raise ValueError("Periodic P0 field contains nonfinite cell averages.")
    return values


def _periodic_p1_owner_integral(view: Any, discretization: Any, values: Any, /) -> float:
    """Exact integral of a local P1 field over this rank's owned (non-halo) cells."""
    field = np.asarray(values, dtype=np.float64)
    cell_dofs = np.asarray(discretization.dof_maps[0].cell_dofs[0], dtype=np.int64)
    owned_cells = np.asarray(view.owned, dtype=np.bool_)
    measures = np.asarray(view.cell_measures, dtype=np.float64)
    if (
        field.shape != (int(discretization.dof_maps[0].global_dof_count),)
        or cell_dofs.shape != (owned_cells.size, 3)
        or measures.shape != owned_cells.shape
        or np.any(~np.isfinite(measures[owned_cells]))
    ):
        raise ValueError("Local P1 rows cannot be paired with owned cell measures.")
    # A P1 field is affine on each straight triangle: its cell integral is the
    # cell measure times its vertex mean.
    return float(
        np.dot(measures[owned_cells], np.mean(field[cell_dofs[owned_cells]], axis=1))
    )


def _periodic_p0_owner_integral(
    view: Any,
    discretization: Any,
    identity: Any,
    owned_values: Any,
    /,
) -> float:
    values = np.full(
        (int(discretization.dof_maps[1].global_dof_count),),
        np.nan,
        dtype=np.float64,
    )
    local_indices = np.asarray(identity.owned_local_indices, dtype=np.int64)
    owned_field = np.asarray(owned_values, dtype=np.float64)
    if owned_field.shape != local_indices.shape:
        raise ValueError(
            "Conservative P0 state rows differ from their owner identity plan."
        )
    values[local_indices] = owned_field
    cell_dofs = np.asarray(discretization.dof_maps[1].cell_dofs[0], dtype=np.int64)
    cell_values = values[cell_dofs[:, 0]]
    owned_cells = np.asarray(view.owned, dtype=np.bool_)
    measures = np.asarray(view.cell_measures, dtype=np.float64)
    if (
        owned_cells.shape != cell_values.shape
        or measures.shape != cell_values.shape
        or np.any(~np.isfinite(cell_values[owned_cells]))
        or np.any(~np.isfinite(measures[owned_cells]))
    ):
        raise ValueError(
            "Conservative P0 content cannot be paired with owned cell measures."
        )
    return float(np.dot(measures[owned_cells], cell_values[owned_cells]))


def _solve_physical_problem(
    compiled: Any, local_dof_counts: tuple[int, ...], /
) -> dict[str, Any]:
    import jax.numpy as jnp

    import phydrax as phx

    field_names = tuple(compiled.form.field_names)
    if field_names != ("u", "content") or len(local_dof_counts) != len(field_names):
        raise ValueError(
            "The physical FE solve requires its accepted P1/P0 field blocks."
        )
    if all(count == 0 for count in local_dof_counts):
        empty = tuple(
            jnp.empty((count,), dtype=jnp.float64) for count in local_dof_counts
        )
        return {
            "values": empty[0],
            "content_values": empty[1],
            "residual_norm": 0.0,
            "rhs_norm": 0.0,
            "minimum_value": None,
            "content_minimum_value": None,
            "physical_integral": 0.0,
            "successful": True,
        }
    if any(count == 0 for count in local_dof_counts):
        raise ValueError("The physical FE solve has only a subset of P1/P0 rows.")
    operator, rhs = compiled.linear_system()
    # The residual oracle below allows 2e-9 * max(1, |rhs|), tighter than the
    # default iterative tolerance (1e-8 relative). The owner-local block mass
    # system is small, so a dense LU solve meets it without an SPD certificate.
    solved = phx.linalg.solve(
        operator,
        rhs,
        policy=phx.linalg.LinearSolvePolicy(phx.linalg.DenseLU()),
    )
    expanded = compiled.expand(solved.value)
    residual = compiled.residual(solved.value)
    if (
        not isinstance(expanded, tuple)
        or not isinstance(rhs, tuple)
        or not isinstance(residual, tuple)
        or any(len(values) != len(field_names) for values in (expanded, rhs, residual))
    ):
        raise RuntimeError("The mixed P1/P0 solve lost its field-block structure.")
    values = tuple(jnp.asarray(value) for value in expanded)
    field_values = tuple(np.asarray(value, dtype=np.float64) for value in values)
    rhs_values = tuple(np.asarray(value, dtype=np.float64) for value in rhs)
    residual_values = tuple(np.asarray(value, dtype=np.float64) for value in residual)
    if any(
        field_values[index].shape != (local_dof_counts[index],)
        or rhs_values[index].shape != (local_dof_counts[index],)
        or residual_values[index].shape != (local_dof_counts[index],)
        for index in range(len(field_names))
    ):
        raise RuntimeError("The mixed P1/P0 solve rows differ from their FE maps.")
    residual_norm = float(
        np.sqrt(sum(float(np.vdot(value, value).real) for value in residual_values))
    )
    rhs_norm = float(
        np.sqrt(sum(float(np.vdot(value, value).real) for value in rhs_values))
    )
    physical_integral = float(np.dot(rhs_values[0], field_values[0]))
    minimum_value = float(np.min(field_values[0]))
    content_minimum_value = float(np.min(field_values[1]))
    tolerance = 2.0e-9
    successful = bool(np.asarray(solved.successful))
    if (
        not successful
        or any(not np.all(np.isfinite(value)) for value in field_values)
        or minimum_value <= 0.0
        or not np.isfinite(residual_norm)
        or residual_norm > tolerance * max(1.0, rhs_norm)
    ):
        raise RuntimeError(
            "The mixed P1/P0 physical solve failed its positivity or residual oracle: "
            f"successful={successful}, minimum={minimum_value!r}, "
            f"residual_norm={residual_norm!r}, rhs_norm={rhs_norm!r}, "
            f"rows={tuple(local_dof_counts)!r}."
        )
    return {
        "values": values[0],
        "content_values": values[1],
        "residual_norm": residual_norm,
        "rhs_norm": rhs_norm,
        "minimum_value": minimum_value,
        "content_minimum_value": content_minimum_value,
        "physical_integral": physical_integral,
        "successful": True,
    }


def _view_winding_images(view: Any, /) -> tuple[int, float]:
    """Authored sites with distinct resident lifted images and their x separation."""
    authored_fractional = np.asarray(_INPUT_FRACTIONAL_POINTS, dtype=np.float64)
    authored_row = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(_INPUT_POINT_IDS, dtype=np.int64).tolist()
        )
    }
    key_source_ids = np.asarray(view.cell_key_source_ids, dtype=np.int64)
    key_windings = np.asarray(view.cell_key_relative_windings, dtype=np.int64)
    if key_windings.ndim != 2 or key_windings.shape[0] != key_source_ids.size:
        raise RuntimeError(
            "Periodic winding-key rows differ from their stable source representatives."
        )
    windings_by_source: dict[int, set[tuple[int, ...]]] = {}
    lifted_x_by_source: dict[int, list[float]] = {}
    # Adapted vertices are keyed by themselves or by their orbit root, which may
    # be resident on another owner only; only authored-site keys carry lifted
    # images of the authored registry.
    resident_vertex_keys = set(np.asarray(view.vertex_ids, dtype=np.int64).tolist())
    resident_vertex_keys.update(
        np.asarray(view.vertex_source_ids, dtype=np.int64).tolist()
    )
    for source_id, winding in zip(key_source_ids, key_windings, strict=True):
        source_id = int(source_id)
        if source_id not in authored_row:
            if source_id not in resident_vertex_keys:
                raise RuntimeError(
                    "Periodic winding row references an unknown source representative "
                    f"{source_id}."
                )
            continue
        winding_tuple = tuple(int(value) for value in winding.tolist())
        windings_by_source.setdefault(source_id, set()).add(winding_tuple)
        lifted_x_by_source.setdefault(source_id, []).append(
            float(authored_fractional[authored_row[source_id]][0] + winding[0])
        )
    # Resident lifted vertices of an authored site are images at their absolute
    # windings; a migrated view keys cells touching adapted vertices by
    # themselves, so its shared images are visible on the vertex lifts.
    vertex_windings_by_source: dict[int, set[tuple[int, ...]]] = {}
    vertex_lifted_x_by_source: dict[int, list[float]] = {}
    for site, winding in zip(
        np.asarray(view.vertex_source_ids, dtype=np.int64).tolist(),
        np.asarray(view.vertex_absolute_windings, dtype=np.int64).tolist(),
        strict=True,
    ):
        if int(site) not in authored_row:
            continue
        vertex_windings_by_source.setdefault(int(site), set()).add(tuple(winding))
        vertex_lifted_x_by_source.setdefault(int(site), []).append(
            float(authored_fractional[authored_row[int(site)]][0] + winding[0])
        )
    separations = [
        max(lifted[site]) - min(lifted[site])
        for windings, lifted in (
            (windings_by_source, lifted_x_by_source),
            (vertex_windings_by_source, vertex_lifted_x_by_source),
        )
        for site, site_windings in windings.items()
        if len(site_windings) > 1
    ]
    shared_winding_count = len(
        {
            site
            for windings in (windings_by_source, vertex_windings_by_source)
            for site, site_windings in windings.items()
            if len(site_windings) > 1
        }
    )
    winding_sensitive_separation = max(separations, default=0.0)
    return shared_winding_count, winding_sensitive_separation


def _periodic_adaptation_transfer_oracle(
    view: Any, source_view: Any, /
) -> dict[str, Any]:
    adaptation = view.adaptive_result
    if adaptation is None:
        if np.asarray(view.cell_ids).size or np.asarray(view.vertex_ids).size:
            raise RuntimeError(
                "A nonempty periodic owner view omitted its adaptation result."
            )
        return {
            "accepted": True,
            "empty_owner": True,
            "source_cell_count": 0,
            "target_cell_count": 0,
            "topology_changed": False,
            "shared_representative_winding_count": 0,
            "constant_field_transfer_max_error": 0.0,
            "nonconstant_interpolation_error": 0.0,
            "nonconstant_interpolation_bound": 0.0,
            "winding_sensitive_lifted_field_image_separation": 0.0,
            "transition_id": None,
        }
    if adaptation.refusal is not None or not bool(
        np.asarray(adaptation.size_evidence.compliant)
    ):
        raise RuntimeError(
            f"Orbit-synchronized native periodic adaptation was refused: {adaptation.refusal!r}."
        )
    source_cell_ids = np.asarray(adaptation.source_cell_ids, dtype=np.int64)
    target_cell_ids = np.asarray(adaptation.target_cell_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(adaptation.target_vertex_ids, dtype=np.int64)
    migration = view.graph_migration_evidence
    rebound = migration is not None and not (
        migration.target_part_id == adaptation.source_part_id
        and migration.target_directory_id == adaptation.source_distribution_id
        and np.array_equal(
            np.asarray(migration.target_cell_ids, dtype=np.int64), source_cell_ids
        )
    )
    # An owner with no adapted rows has no transfer action; after a rebinding
    # repartition its view may own migrated cells of other owners' adaptation.
    if (
        adaptation.vertex_stencil is None
        and not target_cell_ids.size
        and (
            rebound
            or (
                not np.asarray(view.cell_ids).size
                and not np.asarray(view.vertex_ids).size
            )
        )
    ):
        # A rebinding repartition may move other owners' adapted cells here; their
        # lifted images are still checked on this owner's resident rows.
        shared_images, image_separation = _view_winding_images(view)
        return {
            "accepted": True,
            "empty_owner": True,
            "source_cell_count": int(source_cell_ids.size),
            "target_cell_count": int(target_cell_ids.size),
            "topology_changed": False,
            "shared_representative_winding_count": shared_images,
            "constant_field_transfer_max_error": 0.0,
            "nonconstant_interpolation_error": 0.0,
            "nonconstant_interpolation_bound": 0.0,
            "winding_sensitive_lifted_field_image_separation": image_separation,
            "transition_id": adaptation.transition_id,
        }
    stencil = _require_periodic_target_stencil(
        view, adaptation, migration, rebound, target_cell_ids, target_vertex_ids
    )
    source_vertex_count, transfer_error, nonconstant_error, interpolation_bound = (
        _measure_periodic_fe_transfer(view, source_view, stencil, rebound)
    )
    shared_winding_count, winding_sensitive_separation = _view_winding_images(view)
    return {
        "accepted": True,
        "empty_owner": False,
        "source_cell_count": int(source_cell_ids.size),
        "target_cell_count": int(target_cell_ids.size),
        "topology_changed": not np.array_equal(
            np.sort(source_cell_ids), np.sort(target_cell_ids)
        ),
        "source_vertex_count": source_vertex_count,
        "target_vertex_count": int(target_vertex_ids.size),
        "transition_id": adaptation.transition_id,
        "vertex_stencil_id": stencil.stencil_id,
        "periodic_topology_id": adaptation.target_periodic_topology_id,
        "owner_directory_id": adaptation.target_owner_directory_id,
        "constant_field_transfer_max_error": transfer_error,
        "nonconstant_periodic_field": "sin(2*pi*(xi_0+2*xi_1))",
        "nonconstant_interpolation_error": nonconstant_error,
        "nonconstant_interpolation_bound": interpolation_bound,
        "orbit_and_winding_identity_preserved": True,
        "shared_representative_winding_count": shared_winding_count,
        "winding_sensitive_lifted_field_image_separation": winding_sensitive_separation,
    }


def _require_periodic_target_stencil(
    view: Any,
    adaptation: OwnerLocalPeriodicAdaptiveResult,
    migration: Any,
    rebound: bool,
    target_cell_ids: np.ndarray,
    target_vertex_ids: np.ndarray,
) -> Any:
    stencil = adaptation.vertex_stencil
    # Owner-local views carry halo cells; an adaptation's local target rows are
    # the owned cells of its accepted view and the vertices of those cells. A
    # later geometry-preserving repartition rebinds the result to a view whose
    # owned cells are the migration's target rows; only the identities resident
    # in both are comparable there (the writer checks group-wide conservation).
    view_cells = np.asarray(view.cell_ids, dtype=np.int64)
    view_vertex_ids = np.asarray(view.vertex_ids, dtype=np.int64)
    owned_cells = view_cells[
        np.asarray(view.cell_owner_ranks, dtype=np.int64) == int(view.owner_rank)
    ]
    owned_cell_set = set(owned_cells.tolist())
    owned_vertex_ids: set[int] = set()
    for block in view.blocks:
        for cell_id, row, valid in zip(
            np.asarray(block.cell_ids).tolist(),
            np.asarray(block.vertices).tolist(),
            np.asarray(block.vertex_valid).tolist(),
            strict=True,
        ):
            if cell_id in owned_cell_set:
                owned_vertex_ids.update(
                    int(view_vertex_ids[vertex])
                    for vertex, present in zip(row, valid, strict=True)
                    if present
                )
    if rebound:
        resident_rows = np.array_equal(
            np.sort(owned_cells),
            np.sort(np.asarray(migration.target_cell_ids, dtype=np.int64)),
        )
    else:
        resident_rows = (
            np.array_equal(np.sort(target_cell_ids), np.sort(owned_cells))
            and set(target_vertex_ids.tolist()) == owned_vertex_ids
        )
    if (
        adaptation.transition_id is None
        or stencil is None
        or adaptation.target_local_view_id != view.local_view_id
        or adaptation.target_topology_id != view.source_topology_id
        or adaptation.target_geometry_id != view.source_geometry_id
        or adaptation.target_periodic_topology_id != view.periodic_topology_id
        or not resident_rows
    ):
        raise RuntimeError(
            "Periodic adaptation target differs from its compact owner-local view."
        )
    # Fixed-width stencils pad short rows with invalid entries; every target row
    # needs at least one valid source entry.
    stencil_valid = np.asarray(stencil.valid, dtype=np.bool_)
    if (
        not stencil.preserves_constants
        or stencil_valid.ndim != 2
        or not np.all(np.any(stencil_valid, axis=1))
    ):
        raise RuntimeError(
            "Periodic FE transfer stencil is incomplete or not constant preserving."
        )

    def keyed_rows(ids: Any, values: Any, /) -> dict[int, tuple[int, ...]]:
        identifiers = np.asarray(ids, dtype=np.int64)
        rows = np.asarray(values, dtype=np.int64)
        if rows.ndim == 0 or rows.shape[0] != identifiers.size:
            raise RuntimeError(
                "Periodic orbit identity rows do not align with their global IDs."
            )
        if not identifiers.size:
            return {}
        rows = rows.reshape((identifiers.size, -1))
        return {
            int(identifier): tuple(int(component) for component in row)
            for identifier, row in zip(identifiers, rows, strict=True)
        }

    def rows_agree(
        produced: dict[int, tuple[int, ...]], resident: dict[int, tuple[int, ...]], /
    ) -> bool:
        if not rebound and not set(produced) <= set(resident):
            return False
        return all(
            resident[key] == value for key, value in produced.items() if key in resident
        )

    if not (
        rows_agree(
            keyed_rows(adaptation.target_vertex_ids, adaptation.vertex_source_ids),
            keyed_rows(view.vertex_ids, view.vertex_source_ids),
        )
        and rows_agree(
            keyed_rows(adaptation.target_vertex_ids, adaptation.vertex_absolute_windings),
            keyed_rows(view.vertex_ids, view.vertex_absolute_windings),
        )
        and rows_agree(
            keyed_rows(
                adaptation.target_cell_ids, adaptation.cell_metadata.cell_windings
            ),
            keyed_rows(view.cell_ids, view.cell_windings),
        )
        and (
            rebound
            or rows_agree(
                keyed_rows(
                    adaptation.target_cell_ids,
                    np.asarray(
                        adaptation.target_cell_owner_ranks, dtype=np.int64
                    ).reshape((-1, 1)),
                ),
                keyed_rows(
                    view.cell_ids,
                    np.asarray(view.cell_owner_ranks, dtype=np.int64).reshape((-1, 1)),
                ),
            )
        )
    ):
        raise RuntimeError(
            "Periodic adaptation changed shared representative or winding identities."
        )
    return stencil


def _measure_periodic_fe_transfer(
    view: Any,
    source_view: Any,
    stencil: Any,
    rebound: bool,
) -> tuple[int, float, float, float]:
    # Stencil sources are vertices of the adaptation's source local mesh (the
    # source view's resident vertices); each is a lift of one authored site.
    authored_ids = np.asarray(_INPUT_POINT_IDS, dtype=np.int64)
    authored_fractional = np.asarray(_INPUT_FRACTIONAL_POINTS, dtype=np.float64)
    authored_row = {
        int(identifier): row for row, identifier in enumerate(authored_ids.tolist())
    }
    source_vertex_ids = np.asarray(source_view.vertex_ids, dtype=np.int64)
    source_vertex_sites = np.asarray(source_view.vertex_source_ids, dtype=np.int64)
    source_windings = np.asarray(source_view.vertex_absolute_windings, dtype=np.int64)
    stencil_source_ids = np.asarray(stencil.source_global_ids, dtype=np.int64)
    active_source_ids = stencil_source_ids[np.asarray(stencil.valid, dtype=np.bool_)]
    if source_vertex_sites.shape != source_vertex_ids.shape or not (
        np.all(np.isin(active_source_ids, source_vertex_ids))
        and all(int(site) in authored_row for site in source_vertex_sites.tolist())
    ):
        raise RuntimeError(
            "Periodic transfer stencil references a source vertex outside the authored "
            "point registry."
        )
    source_ids = source_vertex_ids
    source_fractional = (
        authored_fractional[
            np.asarray(
                [authored_row[int(site)] for site in source_vertex_sites.tolist()],
                dtype=np.int64,
            ).reshape(-1)
        ]
        + source_windings
    )
    wave = np.asarray((1.0, 2.0), dtype=np.float64)
    source_field = np.sin(2.0 * np.pi * (source_fractional @ wave))
    transferred_constant = np.asarray(
        stencil.apply(source_ids, np.ones(source_ids.size, dtype=np.float64)),
        dtype=np.float64,
    )
    transfer_error = float(np.max(np.abs(transferred_constant - 1.0), initial=0.0))
    if transfer_error > 1.0e-12:
        raise RuntimeError("Periodic adaptation failed constant FE transfer.")
    transferred_periodic = np.asarray(
        stencil.apply(source_ids, source_field), dtype=np.float64
    )
    target_vertex_rows = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(view.vertex_ids, dtype=np.int64).tolist()
        )
    }
    stencil_target_ids = np.asarray(stencil.target_global_ids, dtype=np.int64)
    resident_stencil = np.asarray(
        [int(identifier) in target_vertex_rows for identifier in stencil_target_ids],
        dtype=np.bool_,
    )
    if not rebound and not np.all(resident_stencil):
        raise RuntimeError("Periodic transfer stencil targets a nonresident vertex.")
    transferred_periodic = transferred_periodic[resident_stencil]
    target_coordinates = np.asarray(view.vertex_coordinates, dtype=np.float64)[
        np.asarray(
            [
                target_vertex_rows[int(identifier)]
                for identifier in stencil_target_ids[resident_stencil]
            ],
            dtype=np.int64,
        )
    ]
    basis = np.asarray(view.source_value.domain.cell.vectors, dtype=np.float64)
    inverse_basis = np.linalg.inv(basis)
    target_fractional = target_coordinates @ inverse_basis
    target_periodic_exact = np.sin(2.0 * np.pi * (target_fractional @ wave))
    nonconstant_error = float(
        np.max(np.abs(transferred_periodic - target_periodic_exact), initial=0.0)
    )
    hessian_vector = 2.0 * np.pi * np.linalg.solve(basis, wave)
    hessian_bound = float(np.dot(hessian_vector, hessian_vector))
    source_fractional_by_id = {
        int(identifier): source_fractional[row]
        for row, identifier in enumerate(source_ids.tolist())
    }
    interpolation_bound = 0.0
    weights = np.asarray(stencil.weights, dtype=np.float64)[resident_stencil]
    validity = np.asarray(stencil.valid, dtype=np.bool_)[resident_stencil]
    source_rows = np.asarray(stencil.source_global_ids, dtype=np.int64)[resident_stencil]
    for target_row, target_point in enumerate(target_fractional):
        row_mask = validity[target_row]
        source_points = np.asarray(
            [
                source_fractional_by_id[int(value)]
                for value in source_rows[target_row, row_mask]
            ],
            dtype=np.float64,
        )
        fractional_delta = source_points - target_point
        fractional_delta -= np.round(fractional_delta)
        physical_delta = fractional_delta @ basis
        row_bound = (
            0.5
            * hessian_bound
            * float(
                np.sum(
                    np.abs(weights[target_row, row_mask])
                    * np.sum(physical_delta * physical_delta, axis=1)
                )
            )
        )
        interpolation_bound = max(interpolation_bound, row_bound)
    if nonconstant_error > interpolation_bound + 1.0e-12:
        raise RuntimeError(
            "Periodic sinusoidal FE transfer exceeded its independent Hessian interpolation bound."
        )
    return source_ids.size, transfer_error, nonconstant_error, interpolation_bound


def _mesh_manifest_recipe(manifest: Any, /) -> tuple[Any, ...]:
    return (
        "mesh-part-manifest-v1",
        manifest.name,
        manifest.part_id,
        manifest.coordinate_contract.to_dict(),
        manifest.intrinsic_dimension,
        manifest.ambient_dimension,
        manifest.source_topology_id,
        manifest.source_geometry_id,
        manifest.distribution_id,
        manifest.manifest_id,
    )


def _source_composition(
    source_view: Any,
    geometry_manifest: Any,
    restart_manifest: Any,
    field_layouts: tuple[Any, ...],
    specification: Any,
    adaptation_specification: Any,
    source_graph_plan: Any,
    target_graph_plan: Any,
    /,
    *,
    archive_safe: bool = False,
) -> Any:
    from phydrax.graph._partition import GraphPartitionPlan
    from phydrax.lifecycle import Composition, CompositionEntry
    from phydrax.meshing._contracts import SurfaceMeshingSpec

    state = restart_manifest.state

    source_value = source_view.source_value
    source_authority = source_view.source_geometry_authority
    if (
        source_value is None
        or source_authority is None
        or getattr(source_value, "source_id", None) != source_view.source_id
        or getattr(source_value, "source_revision", None) != source_view.source_revision
        or getattr(source_authority, "source_id", None) != source_view.source_id
        or getattr(source_authority, "source_revision", None)
        != source_view.source_revision
        or source_view.owner_directory_data.source_manifest_id == ""
    ):
        raise ValueError(
            "Compact owner-local source, geometry authority, or directory data is stale."
        )
    source_entry = CompositionEntry(
        source_value,
        entry_id="mesh/source",
        role="topology",
        owner_id="phydrax.meshing",
        structure_id=source_view.source_mesh_id,
        revision_id=source_view.source_revision,
        semantics_id=source_value.binding_id,
    )
    if (
        not isinstance(specification, SurfaceMeshingSpec)
        or not isinstance(adaptation_specification, SurfaceMeshingSpec)
        or not isinstance(source_graph_plan, GraphPartitionPlan)
        or not isinstance(target_graph_plan, GraphPartitionPlan)
        or specification.scope.source_id != source_view.source_id
        or specification.scope.source_revision != source_view.source_revision
        or adaptation_specification.scope.source_id != source_view.source_id
        or adaptation_specification.scope.source_revision != source_view.source_revision
    ):
        raise TypeError(
            "Cold FE archive request roots are not the exact typed source plans."
        )
    specification_entry = CompositionEntry(
        specification,
        entry_id="mesh/specification",
        role="discretization",
        owner_id="phydrax.meshing",
        structure_id=specification.specification_id,
        revision_id=specification.specification_id,
        semantics_id="native-periodic-surface-specification",
        dependencies=(
            source_entry.binding("structure"),
            source_entry.binding("revision"),
        ),
    )
    adaptation_specification_entry = CompositionEntry(
        adaptation_specification,
        entry_id="mesh/adaptation-specification",
        role="discretization",
        owner_id="phydrax.meshing",
        structure_id=adaptation_specification.specification_id,
        revision_id=adaptation_specification.specification_id,
        semantics_id="native-periodic-adaptation-surface-specification",
        dependencies=(
            source_entry.binding("structure"),
            source_entry.binding("revision"),
        ),
    )
    source_graph_entry = CompositionEntry(
        source_graph_plan,
        entry_id="mesh/source-graph-plan",
        role="prepared-graph",
        owner_id="phydrax.graph",
        structure_id=source_graph_plan.plan_id,
        revision_id=source_graph_plan.plan_id,
        semantics_id="native-periodic-source-graph-plan",
        dependencies=(specification_entry.binding("revision"),),
    )
    target_graph_entry = CompositionEntry(
        target_graph_plan,
        entry_id="mesh/target-graph-plan",
        role="prepared-graph",
        owner_id="phydrax.graph",
        structure_id=target_graph_plan.plan_id,
        revision_id=target_graph_plan.plan_id,
        semantics_id="native-periodic-repartition-graph-plan",
        dependencies=(adaptation_specification_entry.binding("revision"),),
    )
    manifest_value = (
        _mesh_manifest_recipe(geometry_manifest) if archive_safe else geometry_manifest
    )
    topology_entry = CompositionEntry(
        manifest_value,
        entry_id="mesh/topology",
        role="topology",
        owner_id="phydrax.meshing",
        structure_id=geometry_manifest.source_topology_id,
        revision_id=geometry_manifest.manifest_id,
        semantics_id="cell-mesh",
        dependencies=(
            source_entry.binding("structure"),
            source_entry.binding("revision"),
            source_entry.binding("semantics"),
            specification_entry.binding("revision"),
            source_graph_entry.binding("revision"),
        ),
    )
    geometry_entry = CompositionEntry(
        manifest_value,
        entry_id="mesh/geometry",
        role="discretization",
        owner_id="phydrax.meshing",
        structure_id=geometry_manifest.source_geometry_id,
        revision_id=geometry_manifest.manifest_id,
        semantics_id="compact-owner-local-geometry",
        dependencies=(
            topology_entry.binding("structure"),
            source_entry.binding("structure"),
            source_entry.binding("revision"),
            source_entry.binding("semantics"),
        ),
    )
    state_entry = CompositionEntry(
        state,
        entry_id="solver/state",
        role="physical-state",
        owner_id="phydrax.solver",
        structure_id=state.topology_id,
        revision_id=state.accepted_id,
        semantics_id="accepted-owner-local-fe-state",
        dependencies=(
            topology_entry.binding("structure"),
            geometry_entry.binding("structure"),
        ),
    )
    if (
        state.field_layouts is None
        or len(state.field_layouts) != len(state.fields)
        or tuple(layout.layout_id for layout in field_layouts)
        != tuple(layout.layout_id for layout in state.field_layouts)
        or len(field_layouts) != len(state.fields)
    ):
        raise ValueError("Cold FE state lost its exact typed field-layout set.")
    field_entries = [
        CompositionEntry(
            field,
            entry_id=f"solver/state/field/{layout.field_spec.name}",
            role="physical-state",
            owner_id="phydrax.solver",
            structure_id=state.topology_id,
            revision_id=state.accepted_id,
            semantics_id=layout.layout_id,
            dependencies=(state_entry.binding("revision"),),
        )
        for field, layout in zip(state.fields, field_layouts, strict=True)
    ]
    restart_entry = CompositionEntry(
        restart_manifest,
        entry_id="solver/restart-manifest",
        role="history",
        owner_id="phydrax.solver",
        structure_id=state.topology_id,
        revision_id=restart_manifest.manifest_id,
        semantics_id="typed-fe-restart-banks",
        dependencies=(state_entry.binding("revision"),),
    )
    entries = [
        source_entry,
        specification_entry,
        adaptation_specification_entry,
        source_graph_entry,
        target_graph_entry,
        topology_entry,
        geometry_entry,
        state_entry,
        *field_entries,
    ]
    if archive_safe:
        entries.append(restart_entry)
    if restart_manifest.auxiliary_layouts is None:
        raise ValueError(
            "FE restart manifest omitted declared auxiliary layout contracts."
        )
    for (name, bank), layout in zip(
        restart_manifest.auxiliary_state,
        restart_manifest.auxiliary_layouts,
        strict=True,
    ):
        entries.append(
            CompositionEntry(
                bank,
                entry_id=f"solver/restart/auxiliary/{name}",
                role=layout.role.value,
                owner_id="phydrax.solver",
                structure_id=layout.layout_id,
                revision_id=restart_manifest.manifest_id,
                semantics_id=layout.semantics_id,
                dependencies=(state_entry.binding("structure"),),
            )
        )
    if restart_manifest.integrator_layouts is None:
        raise ValueError(
            "FE restart manifest omitted declared integrator layout contracts."
        )
    for (name, bank), layout in zip(
        restart_manifest.integrator_state,
        restart_manifest.integrator_layouts,
        strict=True,
    ):
        entries.append(
            CompositionEntry(
                bank,
                entry_id=f"solver/restart/integrator/{name}",
                role=layout.role.value,
                owner_id="phydrax.solver",
                structure_id=layout.layout_id,
                revision_id=restart_manifest.manifest_id,
                semantics_id=layout.semantics_id,
                dependencies=(state_entry.binding("structure"),),
            )
        )
    if restart_manifest.material_layouts is None:
        raise ValueError(
            "FE restart manifest omitted its declared material layout contract."
        )
    if state.materials is None:
        raise ValueError(
            "The owner-local FE profile requires its typed material transaction."
        )
    entries.append(
        CompositionEntry(
            state.materials,
            entry_id="solver/state/materials",
            role="model-state",
            owner_id="phydrax.solver",
            structure_id=state.materials.layout_id,
            revision_id=state.materials.transaction_id,
            semantics_id=(
                "replicated-material-transaction"
                if state.materials.ownership is None
                else "owned-material-transaction"
            ),
            dependencies=(state_entry.binding("structure"),),
        )
    )
    return Composition(entries, boundary_id="native-cold-owner-local-fe-restart")


def _restore_composition(value: Any, /) -> Any:
    from phydrax._model._structure import FiniteElementAcceptedStateArchiveRecipe
    from phydrax.equations import MaterialTransaction
    from phydrax.lifecycle import Composition, CompositionEntry
    from phydrax.meshing._model_codec import restore_model_archive_value
    from phydrax.meshing.providers._native_periodic import NativePeriodicSource
    from phydrax.solver._finite_element_schedule import (
        FiniteElementAcceptedState,
        FiniteElementRestartManifest,
    )

    if not isinstance(value, Composition):
        raise TypeError("Owner-local FE artifact root is not a Composition.")
    rebuilt_entries = []
    rebuilt_state = None
    rebuilt_restart = None
    for entry in value.entries:
        item = entry.value
        if isinstance(item, NativePeriodicSource):
            item = NativePeriodicSource.from_stored_fields(item)
        if entry.entry_id == "solver/state":
            if type(item) is FiniteElementAcceptedStateArchiveRecipe:
                item = FiniteElementAcceptedState.from_archive_recipe(item)
            elif type(item) is FiniteElementAcceptedState:
                item = FiniteElementAcceptedState.from_stored_fields(item)
            else:
                raise TypeError(
                    "Owner-local FE archive omitted its canonical accepted-state recipe."
                )
            if item.accepted_id != entry.revision_id:
                raise ValueError(
                    "Owner-local FE archive changed accepted-state identity."
                )
            rebuilt_state = item
        elif entry.entry_id == "solver/restart-manifest":
            if not isinstance(item, FiniteElementRestartManifest):
                raise TypeError(
                    "Owner-local FE archive omitted its typed restart manifest."
                )
            item = FiniteElementRestartManifest.from_stored_fields(item)
            rebuilt_restart = item
        elif entry.entry_id == "solver/state/materials":
            if type(item) is not MaterialTransaction:
                raise TypeError("Owner-local FE material root has the wrong type.")
            item = restore_model_archive_value(item)
        rebuilt_entries.append(
            CompositionEntry(
                item,
                entry_id=entry.entry_id,
                role=entry.role,
                owner_id=entry.owner_id,
                structure_id=entry.structure_id,
                revision_id=entry.revision_id,
                semantics_id=entry.semantics_id,
                dependencies=entry.dependencies,
            )
        )
    if (
        rebuilt_state is None
        or rebuilt_restart is None
        or rebuilt_restart.state.accepted_id != rebuilt_state.accepted_id
    ):
        raise ValueError("Owner-local FE state and restart-bank recipes disagree.")
    rebuilt = Composition(rebuilt_entries, boundary_id=value.boundary_id)
    if (
        rebuilt.composition_id != value.composition_id
        or rebuilt.structure_id != value.structure_id
    ):
        raise ValueError(
            "Owner-local FE archive reconstruction changed composition identity."
        )
    return rebuilt


def _false_periodic_transfer_claim(
    result: OwnerLocalPeriodicAdaptiveResult, claim: _FalseTransferClaim, /
) -> OwnerLocalPeriodicAdaptiveResult:
    from phydrax.meshing._lineage import VertexInterpolationStencil
    from phydrax.typing import parse

    claim = parse(claim, _FalseTransferClaim, "false_claim")
    match claim:
        case "stencil":
            stencil = result.vertex_stencil
            if stencil is None:
                raise RuntimeError("The forged stencil case needs a nonempty owner.")
            valid = np.asarray(stencil.valid)
            rows = np.asarray(stencil.source_global_ids).copy()
            identifiers = np.unique(rows[valid])
            if identifiers.size < 2:
                raise RuntimeError(
                    "The forged stencil case needs distinct source vertices."
                )
            column = int(np.flatnonzero(valid[0])[0])
            rows[0, column] = identifiers[identifiers != rows[0, column]][0]
            changed = result._replace(
                vertex_stencil=VertexInterpolationStencil(
                    stencil.source_entity_set_id,
                    stencil.target_entity_set_id,
                    stencil.target_global_ids,
                    rows,
                    stencil.weights,
                    stencil.valid,
                    exact_weights=stencil.exact_weights,
                )
            )
        case "measures":
            changed = result._replace(
                source_cell_measures=tuple(
                    2 * value for value in result.source_cell_measures
                ),
                target_cell_measures=tuple(
                    2 * value for value in result.target_cell_measures
                ),
            )
        case _:
            assert_never(claim)
    return changed._replace(result_id=changed._computed_result_id())


def _live_family_field_step(
    source_assembly: Any,
    target_assembly: Any,
    restart: Any,
    composition: Any,
    group: Any,
    rank: int,
    /,
    *,
    topology_change: bool,
    refuse: bool = False,
    false_claim: _FalseTransferClaim | None = None,
) -> tuple[Any, tuple[Any, Any, Any, Any]]:
    """Use the existing FE transaction for one explicit accepted transition."""
    import jax

    import phydrax as phx
    from phydrax.meshing._assembly import MeshPartManifest

    source_view = source_assembly.parts[0].carrier
    target_view = target_assembly.parts[0].carrier
    if false_claim is not None and rank == 0:
        import equinox as eqx

        from phydrax.meshing._device_adaptation import OwnerLocalPeriodicAdaptiveResult

        if not isinstance(target_view.adaptive_result, OwnerLocalPeriodicAdaptiveResult):
            raise TypeError("The forged transfer case needs an accepted periodic result.")
        changed = _false_periodic_transfer_claim(target_view.adaptive_result, false_claim)
        target_view = eqx.tree_at(
            lambda view: view.adaptive_result,
            target_view,
            changed,
            is_leaf=lambda value: isinstance(value, OwnerLocalPeriodicAdaptiveResult),
        )
    source_discretization, source_compiled, source_identities, source_layouts = (
        _compile_owner_local_problem(source_view, group, rank)
    )
    target_prepared = _compile_owner_local_problem(target_view, group, rank)
    target_discretization, target_compiled, target_identities, target_layouts = (
        target_prepared
    )
    if restart.state.prepared_id != source_discretization.prepared_id:
        raise ValueError("Live-family step source FE preparation changed on restore.")
    auxiliary = restart.auxiliary_layouts
    if (
        auxiliary is None
        or restart.integrator_layouts is None
        or restart.material_layouts is None
    ):
        raise ValueError(
            "Live-family transition omitted declared history/material roles."
        )
    target_auxiliary = tuple(
        phx.solver.FiniteElementRestartStateLayout(
            layout.name,
            layout.role,
            layout.association,
            ownership=target_identities[index].ownership(),
        )
        if index < 2
        else phx.solver.FiniteElementRestartStateLayout.from_stored_fields(layout)
        for index, layout in enumerate(auxiliary)
    )
    target_template = _source_composition(
        target_view,
        MeshPartManifest.from_part(target_assembly.parts[0]),
        restart,
        source_layouts,
        composition.entry("mesh/specification").value,
        composition.entry("mesh/adaptation-specification").value,
        composition.entry("mesh/source-graph-plan").value,
        composition.entry("mesh/target-graph-plan").value,
    )
    transaction = phx.solver.FiniteElementTopologyTransaction(
        lambda mesh, fields, materials, lineage, args: (
            not (refuse and rank == 1)
            and len(fields) == 2
            and all(np.all(np.isfinite(np.asarray(field))) for field in fields)
        ),
        transaction_id="cold-live-family-coarsening"
        if topology_change
        else "cold-live-family-placement",
    )
    arguments: dict[str, Any] = {
        "state_entry_id": "solver/state",
        "geometry_entry_id": "mesh/geometry",
        "field_entry_ids": (
            ("u", "solver/state/field/u"),
            ("content", "solver/state/field/content"),
        ),
        "material_entry_id": "solver/state/materials",
        "auxiliary_entry_ids": tuple(
            (layout.name, f"solver/restart/auxiliary/{layout.name}")
            for layout in auxiliary
        ),
        "integrator_entry_ids": tuple(
            (layout.name, f"solver/restart/integrator/{layout.name}")
            for layout in restart.integrator_layouts
        ),
        "target_auxiliary_layouts": target_auxiliary,
        "target_integrator_layouts": restart.integrator_layouts,
        "target_material_layouts": restart.material_layouts,
        "retain_entry_ids": (
            "mesh/source",
            "mesh/specification",
            "mesh/adaptation-specification",
            "mesh/source-graph-plan",
            "mesh/target-graph-plan",
        ),
        "reprepare_entries": (
            target_template.entry("mesh/topology"),
            target_template.entry("mesh/geometry"),
        ),
        "axis_name": "cold_live_coarsen" if topology_change else "cold_live_repartition",
    }
    if topology_change:
        result = transaction.adapt_owner_local(
            restart,
            source_compiled,
            target_compiled,
            source_identities,
            target_identities,
            target_view.adaptive_result,
            composition,
            group,
            source_view,
            target_view,
            **arguments,
        )
    else:
        result = transaction.repartition(
            restart,
            source_compiled,
            target_compiled,
            source_identities,
            target_identities,
            target_view.graph_migration_evidence,
            composition,
            group,
            source_view,
            target_view,
            **arguments,
        )
    if refuse or false_claim is not None:
        before_leaves, before_tree = jax.tree_util.tree_flatten(restart)
        after_leaves, after_tree = jax.tree_util.tree_flatten(result.manifest)

        def unchanged(first: Any, second: Any) -> bool:
            if hasattr(first, "dtype") and jax.dtypes.issubdtype(
                first.dtype, jax.dtypes.prng_key
            ):
                return np.array_equal(
                    np.asarray(jax.random.key_data(first)),
                    np.asarray(jax.random.key_data(second)),
                )
            return np.array_equal(np.asarray(first), np.asarray(second))

        if (
            bool(np.asarray(result.committed))
            or result.state.accepted_id != restart.state.accepted_id
            or result.manifest.manifest_id != restart.manifest_id
            or before_tree != after_tree
            or len(before_leaves) != len(after_leaves)
            or any(
                not unchanged(first, second)
                for first, second in zip(before_leaves, after_leaves, strict=True)
            )
        ):
            raise RuntimeError(
                f"Rejected {false_claim or 'policy'} coarsen changed the accepted state."
            )
    elif not bool(np.asarray(result.committed)) or result.rebind_receipt is None:
        raise RuntimeError(
            f"Live-family accepted field transition refused: {result.diagnostics}"
        )
    return result, target_prepared


def _live_family_geometry_root(view: Any, specification: Any, plan: Any, /) -> Any:
    from phydrax.lifecycle import Composition, CompositionEntry

    specification_entry = CompositionEntry(
        specification,
        entry_id="owner-local-adaptive/specification",
        role="interface-route",
        owner_id="phydrax.meshing",
        structure_id=specification.target.target_id,
        revision_id=specification.specification_id,
        semantics_id="current-periodic-adaptive-meshing-specification",
    )
    plan_entry = CompositionEntry(
        plan,
        entry_id="owner-local-adaptive/graph-plan",
        role="prepared-graph",
        owner_id="phydrax.graph",
        structure_id=plan.plan_id,
        revision_id=plan.plan_id,
        semantics_id="current-owner-local-graph-partition-plan",
    )
    view_entry = CompositionEntry(
        view,
        entry_id="owner-local-adaptive/view",
        role="discretization",
        owner_id="phydrax.discretization",
        structure_id=view.geometry_layout_id,
        revision_id=view.distribution_id,
        semantics_id="native-periodic-owner-local-adaptive-cell-geometry",
        dependencies=(
            specification_entry.binding("revision"),
            plan_entry.binding("revision"),
        ),
    )
    return Composition(
        (specification_entry, plan_entry, view_entry),
        boundary_id="owner-local-periodic-adaptive-cold-restore",
    )


def _authored_split_placement(
    view: Any, proposal: Any, plan: Any, group: Any, rank: int, /
) -> Any:
    """Exchange two equally weighted cells to author a split without changing loads."""
    from phydrax.graph._distributed_partition import (
        _global_ids_and_labels_identity,
        _global_migration_identity,
        _group_mesh,
        DistributedGraphPartitionResult,
    )
    from phydrax.meshing._distribution import (
        _owner_group_allgather,
        _owner_group_fail_if_any,
        _owner_local_keyed_target_owners,
        OwnerLocalGraphPartitionEvidence,
    )

    ids = np.asarray(view.owned_cell_ids, dtype=np.int64)
    labels = np.asarray(proposal.result.owners, dtype=np.int32).copy()
    forest = view.adaptive_result.live_forest.records
    fields = forest.cell_field_map()
    forest_ids = np.asarray(forest.cell_ids, dtype=np.int64)
    parents = np.asarray(fields["parent_ids"], dtype=np.int64)
    active = np.asarray(fields["active"], dtype=np.bool_)
    rows = {int(identifier): row for row, identifier in enumerate(forest_ids)}
    roots = {}
    for identifier in ids:
        root = int(identifier)
        while parents[rows[root]] >= 0:
            root = int(parents[rows[root]])
        roots[int(identifier)] = root
    error = None
    if ids.size:
        positions = {int(identifier): row for row, identifier in enumerate(ids)}
        families: dict[int, list[int]] = {}
        for identifier in forest_ids[active]:
            identifier = int(identifier)
            if identifier in positions:
                families.setdefault(roots[identifier], []).append(identifier)
        if not any(
            len({int(labels[positions[cell]]) for cell in family}) > 1
            for family in families.values()
        ):
            pair = None
            for root, family in sorted(families.items()):
                if len(family) < 2:
                    continue
                for cell in sorted(family):
                    source = int(labels[positions[cell]])
                    for other in sorted(positions):
                        if (
                            roots[other] != root
                            and int(labels[positions[other]]) != source
                        ):
                            pair = (positions[cell], positions[other])
                            break
                    if pair is not None:
                        break
                if pair is not None:
                    break
            if pair is None:
                error = "Authored split requires a live family and an equal-weight cell on another target."
            else:
                first, second = pair
                labels[first], labels[second] = labels[second], labels[first]
    _owner_group_fail_if_any(
        error, group, "cold_authored_split_choice", "authored split placement"
    )
    neighbors = np.asarray(view.cell_neighbor_ids, dtype=np.int64)
    offsets = np.asarray(view.cell_neighbor_offsets, dtype=np.int64)
    edge_labels = _owner_local_keyed_target_owners(
        neighbors[:, None],
        ids[:, None],
        labels,
        rank,
        group,
        "periodic-live-cell",
        "cold_authored_split_edges",
        require_exact_coverage=False,
        allow_duplicate_queries=True,
    )
    weights = np.asarray(view.cell_neighbor_weights, dtype=np.int64)
    local_cut = sum(
        int(weights[edge])
        for row, identifier in enumerate(ids)
        for edge in range(int(offsets[row]), int(offsets[row + 1]))
        if identifier < neighbors[edge] and labels[row] != edge_labels[edge]
    )
    observations = np.asarray(
        _owner_group_allgather(
            np.concatenate((np.bincount(labels, minlength=plan.part_count), [local_cut])),
            group,
            "cold_authored_split_loads",
        ),
        dtype=np.int64,
    )
    loads = np.sum(observations[:, : plan.part_count], axis=0)
    targets = np.asarray(proposal.result.target_weights, dtype=np.int64)
    capacities = np.asarray(proposal.result.capacity_weights, dtype=np.int64)
    if not np.array_equal(loads, np.asarray(proposal.result.part_weights)):
        raise ValueError("Authored split changed the native partition's measured loads.")
    feasible = bool(np.all(loads <= capacities)) and (
        not plan.require_nonempty or bool(np.all(loads > 0))
    )
    mesh, _, _ = _group_mesh(group, "cold_authored_split_identity")
    identity = _global_ids_and_labels_identity(
        ids, labels, mesh, "cold_authored_split_identity"
    )
    migration_id, migration_count, migration_weight = _global_migration_identity(
        ids,
        np.full(ids.shape, rank, dtype=np.int32),
        labels,
        np.ones(ids.shape, dtype=np.int64),
        mesh,
        "cold_authored_split_identity",
        proposal.result.graph_id,
        plan.plan_id,
    )
    positive = targets > 0
    result = DistributedGraphPartitionResult(
        ids,
        labels,
        loads,
        targets,
        capacities,
        int(np.sum(observations[:, -1])),
        float(np.max(loads[positive] / targets[positive])),
        feasible,
        migration_count,
        migration_weight,
        proposal.result.graph_id,
        plan.plan_id,
        migration_id,
        identity,
        "phydrax-owner-local-authored-placement",
    )
    return OwnerLocalGraphPartitionEvidence(
        result, view.local_view_id, view.periodic_face_coverage_id, view.distribution_id
    )


def _write_split_live_family_state(
    assembly: Any,
    restart: Any,
    base_specification: Any,
    specification: Any,
    source_plan: Any,
    target_plan: Any,
    group: Any,
    rank: int,
    archive: Path,
    /,
) -> dict[str, Any]:
    from jax.experimental import multihost_utils

    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.graph import GraphPartitionPlan
    from phydrax.meshing._assembly import MeshPartManifest
    from phydrax.meshing._distribution import partition_owner_local_graph
    from phydrax.meshing._model_codec import write_model_artifact
    from phydrax.meshing.providers._native_periodic import (
        _repartition_owner_local_periodic_assembly,
    )

    split_plan = GraphPartitionPlan(
        3,
        target_shares=np.asarray((0.5, 0.5, 0.0), dtype=np.float64),
        maximum_imbalance=source_plan.maximum_imbalance,
        require_nonempty=False,
        refinement_passes=source_plan.refinement_passes,
    )
    proposal = partition_owner_local_graph(
        assembly, split_plan, group, axis_name="cold_live_split_graph"
    )
    if not proposal.result.feasible:
        raise RuntimeError(f"Authored split placement is infeasible: {proposal.result}")
    proposal = _authored_split_placement(
        assembly.parts[0].carrier, proposal, split_plan, group, rank
    )
    split_assembly = _repartition_owner_local_periodic_assembly(
        assembly,
        proposal,
        group,
        current_specification=specification,
        graph_partition_plan=split_plan,
        axis_name="cold_live_split_mesh",
    )
    view = assembly.parts[0].carrier
    _, _, _, layouts = _compile_owner_local_problem(view, group, rank)
    composition = _source_composition(
        view,
        MeshPartManifest.from_part(assembly.parts[0]),
        restart,
        layouts,
        base_specification,
        specification,
        source_plan,
        target_plan,
    )
    moved, target_prepared = _live_family_field_step(
        assembly, split_assembly, restart, composition, group, rank, topology_change=False
    )
    split_view = split_assembly.parts[0].carrier
    if (
        not isinstance(split_view, OwnerLocalCellGeometry)
        or split_view.adaptive_result is None
        or split_view.adaptive_result.live_forest is None
    ):
        raise TypeError("Split placement lacks its current live family view.")
    forest = split_view.adaptive_result.live_forest.records
    fields = forest.cell_field_map()
    ids = np.asarray(forest.cell_ids, dtype=np.int64)
    rows = {int(identifier): row for row, identifier in enumerate(ids)}
    parent_ids = np.asarray(fields["parent_ids"], dtype=np.int64)
    owners = np.asarray(forest.cell_owner_ranks, dtype=np.int32)
    root_owners: dict[int, set[int]] = {}
    for row in np.flatnonzero(np.asarray(fields["active"], dtype=np.bool_)):
        root = int(ids[row])
        while parent_ids[rows[root]] >= 0:
            root = int(parent_ids[rows[root]])
        root_owners.setdefault(root, set()).add(int(owners[row]))
    local_split_count = sum(len(values) > 1 for values in root_owners.values())
    split_count = int(
        np.max(
            np.asarray(
                multihost_utils.process_allgather(
                    np.asarray(local_split_count, dtype=np.int64)
                )
            )
        )
    )
    if split_count == 0:
        raise RuntimeError(
            "Cold continuation partition did not actually split a live family."
        )
    current_composition = _source_composition(
        split_view,
        MeshPartManifest.from_part(split_assembly.parts[0]),
        moved.manifest,
        target_prepared[3],
        base_specification,
        specification,
        split_plan,
        target_plan,
        archive_safe=True,
    )
    from phydrax.lifecycle import Composition, CompositionEntry

    p0_keys = np.asarray(target_prepared[2][1].ownership().dof_keys, dtype=np.int64)
    density_by_id = {
        int(key[1]): float(value) + 2.0
        for key, value in zip(p0_keys, np.asarray(moved.state.fields[1]), strict=True)
    }
    from phydrax.meshing._distribution import _owner_local_multiset_identity

    density_revision = _owner_local_multiset_identity(
        "physical-cell-average-density",
        (split_view.source_topology_id,),
        tuple(
            (int(identifier), density_by_id[int(identifier)])
            for identifier in np.asarray(split_view.owned_cell_ids)
        ),
        split_view.source_id,
        split_view.source_revision,
        group,
        "cold_live_fv_revision",
    )
    fv_entry = CompositionEntry(
        np.asarray(
            [
                density_by_id[int(identifier)]
                for identifier in np.asarray(split_view.owned_cell_ids)
            ],
            dtype=np.float64,
        ),
        entry_id="fv/cell-density",
        role="physical-state",
        owner_id="phydrax.discretization.finite_volume",
        structure_id=split_view.source_topology_id,
        revision_id=density_revision,
        semantics_id="physical-cell-average-density",
    )
    contract = split_assembly.parts[0].coordinate_contract
    contract_entry = CompositionEntry(
        contract.to_dict(),
        entry_id="mesh/coordinate-contract",
        role="physical-state",
        owner_id="phydrax.meshing",
        structure_id=contract.spatial_id,
        revision_id=contract.spatial_id,
        semantics_id="spatial-coordinate-contract",
    )
    state_root = Composition(
        (*current_composition.entries, fv_entry, contract_entry),
        boundary_id=current_composition.boundary_id,
    )
    write_model_artifact(
        archive,
        _live_family_geometry_root(split_view, specification, split_plan),
        limits=None,
    )
    write_model_artifact(Path(f"{archive}.state"), state_root, limits=None)
    return {
        "split_family_count": split_count,
        "split_plan_id": split_plan.plan_id,
        "split_accepted_id": moved.state.accepted_id,
        "split_distribution_id": split_view.distribution_id,
        "split_archive_bytes": archive.stat().st_size
        + Path(f"{archive}.state").stat().st_size,
    }


def _live_family_geometry_identity(view: Any, group: Any, /) -> str:
    """Partition-independent exact quotient-cell geometry, without a mesh gather."""
    from fractions import Fraction

    from phydrax.meshing._distribution import _owner_local_multiset_identity

    vectors = tuple(
        tuple(Fraction.from_float(float(x)) for x in row) for row in _CELL_BASIS
    )
    determinant = vectors[0][0] * vectors[1][1] - vectors[0][1] * vectors[1][0]
    exact = view.exact_vertex_coordinates
    if exact is None:
        if np.asarray(view.cell_ids).size or np.asarray(view.vertex_ids).size:
            raise ValueError(
                "Nonempty live-family reference requires exact lifted geometry."
            )
        exact = ()
    owners = dict(
        zip(
            map(int, np.asarray(view.cell_ids)),
            map(int, np.asarray(view.cell_owner_ranks)),
            strict=True,
        )
    )
    records = []
    for block in view.blocks:
        for identifier, vertex_rows in zip(
            np.asarray(block.cell_ids), np.asarray(block.vertices), strict=True
        ):
            if owners[int(identifier)] != view.owner_rank:
                continue
            fractional = tuple(
                (
                    (
                        exact[int(row)][0] * vectors[1][1]
                        - exact[int(row)][1] * vectors[1][0]
                    )
                    / determinant,
                    (
                        vectors[0][0] * exact[int(row)][1]
                        - vectors[0][1] * exact[int(row)][0]
                    )
                    / determinant,
                )
                for row in vertex_rows
            )
            anchor = min(
                fractional, key=lambda point: tuple(value % 1 for value in point)
            )
            shift = tuple(value.numerator // value.denominator for value in anchor)
            key = tuple(
                sorted(
                    tuple(
                        (
                            (value - shift[axis]).numerator,
                            (value - shift[axis]).denominator,
                        )
                        for axis, value in enumerate(point)
                    )
                    for point in fractional
                )
            )
            records.append((key, key))
    return _owner_local_multiset_identity(
        "live-periodic-quotient-cell-reference",
        (
            "triangle",
            tuple(tuple((x.numerator, x.denominator) for x in row) for row in vectors),
        ),
        tuple(records),
        "native-cold-owner-local-reference",
        None,
        group,
        "cold_live_geometry_reference",
    )


def _coarse_live_specification(specification: Any, /) -> Any:
    from phydrax.meshing._contracts import SurfaceMeshingSpec
    from phydrax.meshing._sizing import SizeControlStrength, UniformSizeControl

    return SurfaceMeshingSpec(
        specification.target,
        specification.scope,
        size_controls=(
            UniformSizeControl(
                specification.scope, 1.8, strength=SizeControlStrength.SOFT
            ),
        ),
        size_compliance=specification.size_compliance,
    )


def _read_coarsen_live_family_state(
    archive: Path, group: Any, rank: int, profile: str, /
) -> dict[str, Any]:
    import phydrax as phx
    from phydrax.lifecycle import Composition
    from phydrax.meshing._assembly import MeshAssembly, MeshPart, MeshPartManifest
    from phydrax.meshing._model_codec import (
        read_model_artifact,
        restore_model_archive_value,
    )

    geometry_root = read_model_artifact(
        archive,
        expected_type=Composition,
        restore=lambda value: restore_model_archive_value(value, execution_group=group),
        limits=None,
    )
    composition = read_model_artifact(
        Path(f"{archive}.state"),
        expected_type=Composition,
        restore=_restore_composition,
        limits=None,
    )
    contract = composition.entry("mesh/coordinate-contract").value
    fv_entry = composition.entry("fv/cell-density")
    view = geometry_root.entry("owner-local-adaptive/view").value
    specification = geometry_root.entry("owner-local-adaptive/specification").value
    plan = geometry_root.entry("owner-local-adaptive/graph-plan").value
    restart = composition.entry("solver/restart-manifest").value
    coordinate_contract = phx.SpatialCoordinateContract.from_dict(contract)
    part = MeshPart(view.part_name, view, coordinate_contract=coordinate_contract)
    assembly = MeshAssembly(
        (part,), global_parts=(MeshPartManifest.from_part(part),), local_rank=rank
    )
    prepared = _compile_owner_local_problem(view, group, rank)
    composition = _source_composition(
        view,
        MeshPartManifest.from_part(part),
        restart,
        prepared[3],
        composition.entry("mesh/specification").value,
        specification,
        plan,
        composition.entry("mesh/target-graph-plan").value,
    )
    source_state_id = restart.state.accepted_id
    (
        reunited,
        reunited_view,
        moved,
        reunited_prepared,
        fv_source_values,
        counts,
        migration_count,
    ) = _reunite_cold_live_families(
        assembly, plan, specification, restart, composition, view, fv_entry, group, rank
    )
    coarsened, coarse_prepared, coarse_view, coarse_counts = _commit_cold_live_coarsening(
        reunited, moved, specification, group, rank, counts
    )
    fv_coarsened, fv_error, fv_residual = _verify_cold_live_fv_overlap(
        reunited_view, coarse_view, group, fv_source_values, coarse_prepared, coarsened
    )
    integrals, bound = _verify_cold_live_fe_conservation(
        reunited_view,
        reunited_prepared,
        moved,
        coarse_view,
        coarse_prepared,
        coarsened,
        restart,
        group,
    )
    solve = _solve_physical_problem(
        coarse_prepared[1],
        tuple(dof_map.global_dof_count for dof_map in coarse_prepared[0].dof_maps),
    )
    return {
        "phase": "coarsen",
        "profile_key": profile,
        "rank": rank,
        "pid": os.getpid(),
        "restored_accepted_id": source_state_id,
        "reunification_migration_count": migration_count,
        "reunified_owner_cell_counts": counts.tolist(),
        "coarsened_owner_cell_counts": coarse_counts.tolist(),
        "geometry_identity": _live_family_geometry_identity(coarse_view, group),
        "coarsening_committed": bool(np.asarray(coarsened.committed)),
        "coarsening_refusal_atomic": True,
        "forged_transfer_claims_refused": list(get_args(_FalseTransferClaim)),
        "source_content_integral": float(integrals[0]),
        "target_content_integral": float(integrals[1]),
        "conservation_bound": bound,
        "fv_overlap_error": fv_error,
        "fv_conservation_residual": fv_residual,
        "fv_source_integral": float(np.asarray(fv_coarsened.source_integral)),
        "fv_target_integral": float(np.asarray(fv_coarsened.target_integral)),
        "physical_residual_norm": solve["residual_norm"],
        "material_history_rng_clock_preserved": True,
    }


def _reunite_cold_live_families(
    assembly: Any,
    plan: Any,
    specification: Any,
    restart: Any,
    composition: Any,
    view: Any,
    fv_entry: Any,
    group: Any,
    rank: int,
) -> tuple[Any, Any, Any, Any, Any, np.ndarray, int]:
    from jax.experimental import multihost_utils

    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.meshing._distribution_migration import (
        _partition_owner_local_periodic_families,
    )
    from phydrax.meshing.providers._native_periodic import (
        _repartition_owner_local_periodic_assembly,
    )

    proposal = _partition_owner_local_periodic_families(
        assembly, plan, group, axis_name="cold_live_reunification_graph"
    )
    if not proposal.result.feasible:
        raise RuntimeError(
            "Authored target shares are infeasible for indivisible live families."
        )
    reunited = _repartition_owner_local_periodic_assembly(
        assembly,
        proposal,
        group,
        current_specification=specification,
        graph_partition_plan=plan,
        axis_name="cold_live_reunification_mesh",
    )
    moved, reunited_prepared = _live_family_field_step(
        assembly, reunited, restart, composition, group, rank, topology_change=False
    )
    reunited_view = reunited.parts[0].carrier
    if not isinstance(reunited_view, OwnerLocalCellGeometry):
        raise TypeError("Reunion lacks its current owner-local geometry.")
    migration = reunited_view.graph_migration_evidence
    if migration is None:
        raise RuntimeError("Family reunification lacks its accepted migration.")
    fv_migration = migration.transfer_keyed_values(
        fv_entry,
        view.owned_cell_ids,
        np.full(np.asarray(view.owned_cell_ids).shape, rank, dtype=np.int32),
        fv_entry.value,
        reunited_view.owned_cell_ids,
        np.full(np.asarray(reunited_view.owned_cell_ids).shape, rank, dtype=np.int32),
        group,
        target_structure_id=reunited_view.source_topology_id,
        key_identity_id="periodic-cell-density",
        axis_name="cold_live_fv_migration",
    )
    fv_source_values = fv_migration.gather_target_local_values(
        reunited_view.cell_ids, group, axis_name="cold_live_fv_ghosts"
    )
    counts = np.asarray(
        multihost_utils.process_allgather(
            np.asarray(reunited_view.owned_cell_ids.size, dtype=np.int64)
        )
    ).reshape(-1)
    if np.count_nonzero(counts) < 2:
        raise RuntimeError(
            "Distributed coarsening requires complete families on at least two owners."
        )
    if proposal.result.migration_count <= 0:
        raise RuntimeError(
            "Split-family reunion did not exercise neighbor-local migration."
        )
    if moved.rebind_receipt is None:
        raise RuntimeError("Family reunion lost its accepted composition.")
    return (
        reunited,
        reunited_view,
        moved,
        reunited_prepared,
        fv_source_values,
        counts,
        proposal.result.migration_count,
    )


def _commit_cold_live_coarsening(
    reunited: Any,
    moved: Any,
    specification: Any,
    group: Any,
    rank: int,
    counts: np.ndarray,
) -> tuple[Any, Any, Any, np.ndarray]:
    from jax.experimental import multihost_utils

    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.meshing.providers._native_periodic import (
        _adapt_owner_local_periodic_assembly,
    )

    coarse_specification = _coarse_live_specification(specification)
    coarse = _adapt_owner_local_periodic_assembly(reunited, coarse_specification, group)
    before_ids = (
        moved.state.accepted_id,
        moved.manifest.manifest_id,
        moved.rebind_receipt.composition.composition_id,
    )
    _live_family_field_step(
        reunited,
        coarse,
        moved.manifest,
        moved.rebind_receipt.composition,
        group,
        rank,
        topology_change=True,
        refuse=True,
    )
    if before_ids != (
        moved.state.accepted_id,
        moved.manifest.manifest_id,
        moved.rebind_receipt.composition.composition_id,
    ):
        raise RuntimeError(
            "Failed coarsening changed the post-reunification accepted state."
        )
    for false_claim in get_args(_FalseTransferClaim):
        _live_family_field_step(
            reunited,
            coarse,
            moved.manifest,
            moved.rebind_receipt.composition,
            group,
            rank,
            topology_change=True,
            false_claim=false_claim,
        )
        if before_ids != (
            moved.state.accepted_id,
            moved.manifest.manifest_id,
            moved.rebind_receipt.composition.composition_id,
        ):
            raise RuntimeError(
                f"Rejected {false_claim} transfer changed the accepted composition."
            )
    coarsened, coarse_prepared = _live_family_field_step(
        reunited,
        coarse,
        moved.manifest,
        moved.rebind_receipt.composition,
        group,
        rank,
        topology_change=True,
    )
    coarse_view = coarse.parts[0].carrier
    if not isinstance(coarse_view, OwnerLocalCellGeometry):
        raise TypeError("Coarsening lacks its current owner-local geometry.")
    coarse_counts = np.asarray(
        multihost_utils.process_allgather(
            np.asarray(coarse_view.owned_cell_ids.size, dtype=np.int64)
        )
    ).reshape(-1)
    if np.sum(coarse_counts) >= np.sum(counts) or np.count_nonzero(coarse_counts) < 2:
        raise RuntimeError(
            "Accepted distributed continuation did not coarsen on multiple owners."
        )
    return coarsened, coarse_prepared, coarse_view, coarse_counts


def _verify_cold_live_fv_overlap(
    reunited_view: Any,
    coarse_view: Any,
    group: Any,
    fv_source_values: Any,
    coarse_prepared: Any,
    coarsened: Any,
) -> tuple[Any, float, float]:
    from phydrax.discretization.finite_volume._owner_local_remap import (
        prepare_owner_local_conservative_remap,
    )

    fv_remap = prepare_owner_local_conservative_remap(
        reunited_view, coarse_view, group, axis_name="cold_live_fv_overlap"
    )
    fv_coarsened = fv_remap.apply_averages(
        fv_source_values,
        reunited_view,
        coarse_view,
        group,
        axis_name="cold_live_fv_overlap",
    )
    p0_keys = np.asarray(coarse_prepared[2][1].ownership().dof_keys, dtype=np.int64)
    expected_density = {
        int(key[1]): float(value) + 2.0
        for key, value in zip(p0_keys, np.asarray(coarsened.state.fields[1]), strict=True)
    }
    expected_fv = np.asarray(
        [
            expected_density[int(identifier)]
            for identifier in np.asarray(fv_coarsened.owned_target_cell_ids)
        ],
        dtype=np.float64,
    )
    fv_error = float(
        np.max(np.abs(np.asarray(fv_coarsened.owned_values) - expected_fv), initial=0.0)
    )
    fv_residual = float(
        np.max(np.abs(np.asarray(fv_coarsened.conservation_residual)), initial=0.0)
    )
    from phydrax.meshing._distribution import _owner_group_fail_with_reasons

    _owner_group_fail_with_reasons(
        None
        if fv_remap.evidence.coverage_complete
        and fv_error <= 1.0e-10
        and fv_residual <= 1.0e-10
        else f"Physical FV overlap disagrees with FE content: coverage={fv_remap.evidence.coverage_complete}, error={fv_error}, residual={fv_residual}.",
        group,
        "cold_live_fv_validation",
    )
    return fv_coarsened, fv_error, fv_residual


def _verify_cold_live_fe_conservation(
    reunited_view: Any,
    reunited_prepared: Any,
    moved: Any,
    coarse_view: Any,
    coarse_prepared: Any,
    coarsened: Any,
    restart: Any,
    group: Any,
) -> tuple[np.ndarray, float]:
    import jax
    from jax.experimental import multihost_utils

    from phydrax.meshing._distribution import _owner_group_fail_with_reasons

    source_integral = _periodic_p0_owner_integral(
        reunited_view,
        reunited_prepared[0],
        reunited_prepared[2][1],
        moved.state.fields[1],
    )
    target_integral = _periodic_p0_owner_integral(
        coarse_view, coarse_prepared[0], coarse_prepared[2][1], coarsened.state.fields[1]
    )
    integrals = (
        np.asarray(
            multihost_utils.process_allgather(
                np.asarray((source_integral, target_integral), dtype=np.float64)
            )
        )
        .reshape((3, 2))
        .sum(axis=0)
    )
    transfer = coarsened.field_transfers[1]
    bound = float(np.sum(np.asarray(transfer.conservation_bound)))
    local_error = None
    try:
        if abs(float(integrals[1] - integrals[0])) > bound:
            raise RuntimeError("Coarsening changed physical P0 content.")
        if (
            coarsened.state.time != restart.state.time
            or coarsened.state.step != restart.state.step
        ):
            raise RuntimeError(
                "Family migration/coarsening changed accepted time or step."
            )
        if (
            coarsened.state.materials.transaction_id
            != restart.state.materials.transaction_id
        ):
            raise RuntimeError(
                "Family migration/coarsening changed replicated material history."
            )
        source_integrators = dict(restart.integrator_state)
        target_integrators = dict(coarsened.manifest.integrator_state)
        for name, value in source_integrators.items():
            target = target_integrators[name]
            source_bytes = (
                jax.random.key_data(value)
                if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
                else value
            )
            target_bytes = (
                jax.random.key_data(target)
                if jax.dtypes.issubdtype(target.dtype, jax.dtypes.prng_key)
                else target
            )
            if not np.array_equal(np.asarray(source_bytes), np.asarray(target_bytes)):
                raise RuntimeError(
                    "Family continuation changed registered RNG/integrator state."
                )
        for index, (_, values) in enumerate(coarsened.manifest.auxiliary_state[:2]):
            if not np.array_equal(
                np.asarray(values), np.asarray(coarsened.state.fields[index])
            ):
                raise RuntimeError(
                    "Family coarsening lost the registered field-history action."
                )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_with_reasons(local_error, group, "cold_live_state_validation")
    return integrals, bound


def _serial_live_family_reference(profile: str, /) -> dict[str, Any]:
    import jax

    import phydrax as phx
    from phydrax._execution_resources import ExecutionGroupSpec
    from phydrax._execution_runtime import ExecutionGroup
    from phydrax.discretization._periodic_cell import PeriodicCell
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.graph import GraphPartitionPlan
    from phydrax.meshing._contracts import (
        CellFamilyPolicy,
        CellMeshingTarget,
        SizeCompliancePolicy,
        SurfaceMeshingSpec,
    )
    from phydrax.meshing._periodic import PeriodicPointOrbits
    from phydrax.meshing._scope import MeshingEntityKind, MeshingScope
    from phydrax.meshing._sizing import SizeControlStrength, UniformSizeControl
    from phydrax.meshing.providers._native_options import NativeMeshingOptions
    from phydrax.meshing.providers._native_periodic import (
        _adapt_owner_local_periodic_assembly,
        NativePeriodicSource,
        prepare_native_periodic,
    )

    if jax.process_count() != 1:
        raise ValueError(
            "The independent serial reference must run outside the owner group."
        )
    device = jax.devices()[0]
    group = ExecutionGroup(
        ExecutionGroupSpec(
            "cold-live-serial-reference",
            (0,),
            ((0, device.id),),
            mesh_axes=(("cold_live_serial", 1),),
        ),
        (device,),
    )
    source_id, size, _, _ = _PROFILE_PARAMETERS[profile]
    cell = PeriodicCell(_CELL_BASIS)
    source = NativePeriodicSource(
        PeriodicPointOrbits(
            cell, np.asarray(cell.cartesian(_INPUT_FRACTIONAL_POINTS)), _INPUT_POINT_IDS
        ),
        source_id,
        f"{source_id}-revision-1",
        point_owner_ranks=np.zeros(_INPUT_POINT_IDS.shape, dtype=np.int32),
    )
    scope = MeshingScope(
        source_id,
        source.source_revision,
        MeshingEntityKind.GEOMETRY,
        2,
        source.scope_entity_set_id(2),
        source.scope_entity_ids(2),
    )
    specification = SurfaceMeshingSpec(
        CellMeshingTarget(2, 2, CellFamilyPolicy(required=("triangle",))),
        scope,
        size_controls=(
            UniformSizeControl(scope, size, strength=SizeControlStrength.SOFT),
        ),
        size_compliance=SizeCompliancePolicy(
            relative_tolerance=0.8, target_statistics=("p50",)
        ),
    )
    fine = prepare_native_periodic(
        source,
        specification,
        NativeMeshingOptions("periodic_delaunay"),
        phx.SpatialCoordinateContract.si(),
    ).execute(
        execution_group=group,
        graph_partition_plan=GraphPartitionPlan(
            1, maximum_imbalance=1.0, require_nonempty=False, refinement_passes=4
        ),
    )
    coarse = _adapt_owner_local_periodic_assembly(
        fine, _coarse_live_specification(specification), group
    )
    fine_view, coarse_view = fine.parts[0].carrier, coarse.parts[0].carrier
    if not isinstance(fine_view, OwnerLocalCellGeometry) or not isinstance(
        coarse_view, OwnerLocalCellGeometry
    ):
        raise TypeError("Serial reference lacks owner-local geometry.")
    return {
        "geometry_identity": _live_family_geometry_identity(coarse_view, group),
        "fine_cell_count": fine_view.owned_cell_ids.size,
        "coarse_cell_count": coarse_view.owned_cell_ids.size,
    }


def _cold_placement_entries(source_composition: Any, manifest: Any, /) -> tuple[Any, Any]:
    from phydrax.lifecycle import CompositionEntry

    source_root = source_composition.entry("mesh/source")
    topology_id = manifest.source_topology_id
    geometry_id = manifest.source_geometry_id
    if topology_id is None or geometry_id is None:
        raise RuntimeError(
            "Current placement manifest lacks topology or geometry identity."
        )
    topology = CompositionEntry(
        manifest,
        entry_id="mesh/topology",
        role="topology",
        owner_id="phydrax.meshing",
        structure_id=topology_id,
        revision_id=manifest.manifest_id,
        semantics_id="cell-mesh",
        dependencies=(
            source_root.binding("structure"),
            source_root.binding("revision"),
            source_root.binding("semantics"),
            source_composition.entry("mesh/specification").binding("revision"),
            source_composition.entry("mesh/adaptation-specification").binding("revision"),
            source_composition.entry("mesh/source-graph-plan").binding("revision"),
            source_composition.entry("mesh/target-graph-plan").binding("revision"),
        ),
    )
    geometry = CompositionEntry(
        manifest,
        entry_id="mesh/geometry",
        role="discretization",
        owner_id="phydrax.meshing",
        structure_id=geometry_id,
        revision_id=manifest.manifest_id,
        semantics_id="compact-owner-local-geometry",
        dependencies=(
            topology.binding("structure"),
            source_root.binding("structure"),
            source_root.binding("revision"),
            source_root.binding("semantics"),
        ),
    )
    return topology, geometry


def _worker(phase: str, archive_root: Path, profile: str, /) -> dict[str, Any]:
    from jax.experimental import multihost_utils

    if phase not in ("write", "read", "coarsen"):
        raise ValueError(f"Unknown owner-local FE worker phase {phase!r}.")
    group, rank = _current_group()
    if phase == "coarsen":
        return _read_coarsen_live_family_state(
            archive_root / f"{profile}-live-rank-{rank}.phx", group, rank, profile
        )
    run = _ColdRankRun(
        group,
        rank,
        profile,
        archive_root,
        archive_root / f"{profile}-rank-{rank}.phx",
        archive_root / f"{profile}-cone-rank-{rank}.phx",
        multihost_utils.process_allgather,
    )
    if phase == "write":
        return _write_owner_local_rank(run)
    return _read_owner_local_rank(run)


class _ColdRankRun(NamedTuple):
    group: ExecutionGroup
    rank: int
    profile: str
    archive_root: Path
    archive: Path
    cone_archive: Path
    allgather: Callable[[Any], Any]

    def gather_scalar(self, value: Any, dtype: Any = np.float64) -> np.ndarray:
        local = np.asarray(value, dtype=dtype)
        return np.asarray(self.allgather(local), dtype=dtype).reshape((3,))

    def gather_rows(self, values: Any, dtype: Any = np.int64) -> np.ndarray:
        local = np.asarray(values, dtype=dtype)
        return np.asarray(self.allgather(local), dtype=dtype).reshape((3, local.size))

    def gather_ragged(self, values: Any) -> np.ndarray:
        local = np.asarray(values, dtype=np.int64).reshape(-1)
        counts = self.gather_scalar(local.size, dtype=np.int64)
        width = max(int(np.max(counts)), 1)
        padded = np.full((width,), -1, dtype=np.int64)
        padded[: local.size] = local
        rows = self.gather_rows(padded)
        return np.concatenate(
            [rows[index, : int(count)] for index, count in enumerate(counts)]
        )

    def require_global_flag(self, local_success: bool, /, contract: str) -> None:
        flags = self.gather_scalar(int(local_success), dtype=np.int32)
        if not np.all(flags == 1):
            raise RuntimeError(
                f"Owner-local FE ranks disagree on {contract}: {flags.tolist()}."
            )

    def verify_periodic_adaptation(
        self, view: Any, source_view: Any, stage: str, /
    ) -> dict[str, Any]:
        local_error = None
        record: dict[str, Any]
        try:
            record = _periodic_adaptation_transfer_oracle(view, source_view)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
            record = {
                "accepted": False,
                "source_cell_count": 0,
                "target_cell_count": 0,
                "topology_changed": False,
                "shared_representative_winding_count": 0,
                "constant_field_transfer_max_error": float("inf"),
                "nonconstant_interpolation_error": float("inf"),
                "nonconstant_interpolation_bound": 0.0,
                "winding_sensitive_lifted_field_image_separation": 0.0,
            }
        if local_error is not None:
            print(f"{stage} rank {self.rank}: {local_error}", file=sys.stderr)
        self.require_global_flag(
            local_error is None and bool(record["accepted"]),
            f"{stage} orbit-synchronized FE adaptation and transfer",
        )
        counts = self.gather_rows(
            (
                int(record["source_cell_count"]),
                int(record["target_cell_count"]),
                int(bool(record.get("topology_changed", False))),
                int(record["shared_representative_winding_count"]),
            )
        )
        if not np.any(counts[:, 3] > 0):
            raise RuntimeError(
                f"{stage} has no distinct winding entities sharing a source representative."
            )
        if not np.any(counts[:, 2] > 0):
            raise RuntimeError(
                f"{stage} did not publish a nontrivial periodic topology adaptation."
            )
        constant_errors = self.gather_scalar(
            float(record["constant_field_transfer_max_error"])
        )
        if float(np.max(constant_errors, initial=0.0)) > 1.0e-12:
            raise RuntimeError(f"{stage} constant FE transfer exceeded 1e-12.")
        nonconstant_errors = self.gather_scalar(
            float(record["nonconstant_interpolation_error"])
        )
        nonconstant_bounds = self.gather_scalar(
            float(record["nonconstant_interpolation_bound"])
        )
        if np.any(nonconstant_errors > nonconstant_bounds + 1.0e-12):
            raise RuntimeError(
                f"{stage} periodic interpolation exceeded its independent analytic bound."
            )
        winding_separations = self.gather_scalar(
            float(record["winding_sensitive_lifted_field_image_separation"])
        )
        if not np.any(winding_separations > 0.0):
            raise RuntimeError(
                f"{stage} winding-sensitive field did not distinguish periodic images."
            )
        record["global_source_cell_count"] = int(np.sum(counts[:, 0]))
        record["global_target_cell_count"] = int(np.sum(counts[:, 1]))
        record["global_topology_changed_owner_count"] = int(np.sum(counts[:, 2]))
        record["global_shared_representative_winding_count"] = int(np.sum(counts[:, 3]))
        record["global_constant_field_transfer_max_error"] = float(
            np.max(constant_errors, initial=0.0)
        )
        record["global_nonconstant_interpolation_max_error"] = float(
            np.max(nonconstant_errors, initial=0.0)
        )
        record["global_nonconstant_interpolation_analytic_bound"] = float(
            np.max(nonconstant_bounds, initial=0.0)
        )
        record["global_winding_sensitive_field_image_separation"] = float(
            np.max(winding_separations, initial=0.0)
        )
        record["stage"] = stage
        return record


def _worker_owned_cells(view: Any) -> np.ndarray:
    cell_ids = np.asarray(view.cell_ids, dtype=np.int64)
    owners = np.asarray(view.cell_owner_ranks, dtype=np.int64)
    return cell_ids[owners == int(view.owner_rank)]


def _worker_cell_owners(view: Any, identifiers: Any) -> np.ndarray:
    owner_by_id = dict(
        zip(
            np.asarray(view.cell_ids, dtype=np.int64).tolist(),
            np.asarray(view.cell_owner_ranks, dtype=np.int64).tolist(),
            strict=True,
        )
    )
    return np.asarray(
        [
            owner_by_id.get(int(identifier), -1)
            for identifier in np.asarray(identifiers, dtype=np.int64).tolist()
        ],
        dtype=np.int64,
    )


def _worker_solve_record(
    compiled: Any, discretization: Any, view: Any, /
) -> dict[str, Any]:
    local_dof_counts = tuple(
        int(dof_map.global_dof_count) for dof_map in discretization.dof_maps
    )
    record = _solve_physical_problem(compiled, local_dof_counts)
    # The local solve covers owned and halo cells; the group integral sums
    # each rank's owned cells exactly once.
    record["physical_integral"] = _periodic_p1_owner_integral(
        view, discretization, record["values"]
    )
    return record


def _write_owner_local_rank(run: _ColdRankRun, /) -> dict[str, Any]:
    geometry = _write_rank_geometry(run)
    state = _write_rank_restart_state(run, geometry)
    archives = _write_rank_archives(run, geometry, state)
    balance = _verify_writer_physical_balance(run, state, geometry)
    return _writer_rank_record(run, geometry, archives, state, balance)


class _WriterGeometry(NamedTuple):
    adaptation_assembly: MeshAssembly
    adaptation_specification: SurfaceMeshingSpec
    adaptation_view: OwnerLocalCellGeometry
    adaptive_result: Any
    finite_element_graph_evidence: Any
    pre_graph_adaptive_result: Any
    source_graph_plan: GraphPartitionPlan
    source_manifest: MeshPartManifest
    source_view: OwnerLocalCellGeometry
    specification: SurfaceMeshingSpec
    target_assembly: MeshAssembly
    target_graph_plan: GraphPartitionPlan
    target_view: OwnerLocalCellGeometry


def _write_rank_geometry(
    run: _ColdRankRun,
) -> _WriterGeometry:
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.meshing._assembly import MeshPartManifest

    gather_ragged = run.gather_ragged
    group = run.group
    profile = run.profile

    source_graph_plan = _source_graph_partition_plan(profile)
    target_graph_plan = _target_graph_partition_plan()
    (
        source_assembly,
        adaptation_assembly,
        target_assembly,
        source_view,
        adaptation_view,
        target_view,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
        finite_element_graph_evidence,
        adaptive_result,
        pre_graph_adaptive_result,
    ) = _owner_local_views(
        group,
        profile,
        source_graph_plan=source_graph_plan,
        target_graph_plan=target_graph_plan,
    )
    if not (
        source_view.source_value
        is adaptation_view.source_value
        is target_view.source_value
    ):
        raise RuntimeError(
            "Base, adapted, and target views changed the retained source root."
        )
    if any(
        not isinstance(view, OwnerLocalCellGeometry)
        for view in (source_view, adaptation_view, target_view)
    ):
        raise TypeError(
            "Native periodic FE production did not return compact owner-local views."
        )
    source_part = source_assembly.parts[0]
    source_manifest = MeshPartManifest.from_part(source_part)
    source_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_writer_source_directory"
    )
    adaptation_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_writer_adaptation_directory"
    )
    target_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_writer_target_directory"
    )
    _verify_writer_source_authority(run, source_assembly, source_part.name, source_view)

    def _optional_id(value: Any, attribute: str, /) -> Any:
        return None if value is None else getattr(value, attribute)

    group_adapted_cells = gather_ragged(adaptive_result.target_cell_ids)
    group_target_owned_cells = gather_ragged(_worker_owned_cells(target_view))
    ancestry_checks = {
        "target_view_result": adaptive_result is target_view.adaptive_result,
        "adaptation_view_result": pre_graph_adaptive_result
        is adaptation_view.adaptive_result,
        "source_topology": adaptive_result.source_topology_id
        == pre_graph_adaptive_result.source_topology_id,
        "target_topology": adaptive_result.target_topology_id
        == pre_graph_adaptive_result.target_topology_id,
        "specification": adaptive_result.specification_id
        == pre_graph_adaptive_result.specification_id,
        "transition": adaptive_result.transition_id
        == pre_graph_adaptive_result.transition_id,
        "lineage": _optional_id(adaptive_result.lineage, "lineage_id")
        == _optional_id(pre_graph_adaptive_result.lineage, "lineage_id"),
        "vertex_transfer": _optional_id(adaptive_result.vertex_transfer, "transfer_id")
        == _optional_id(pre_graph_adaptive_result.vertex_transfer, "transfer_id"),
        "vertex_stencil": _optional_id(adaptive_result.vertex_stencil, "stencil_id")
        == _optional_id(pre_graph_adaptive_result.vertex_stencil, "stencil_id"),
        "view_topology": adaptive_result.target_topology_id
        == target_view.source_topology_id,
        "view_local_view": adaptive_result.target_local_view_id
        == target_view.local_view_id,
        "view_distribution": adaptive_result.target_distribution_id
        == target_view.distribution_id,
        "view_owner_directory": adaptive_result.target_owner_directory_id
        == target_view.distribution_id,
        # The rebound result keeps this rank's accepted adaptation rows (its
        # pre-graph owned cells); the repartitioned view owns the migration's
        # target rows and carries halo cells besides. Across the group the
        # owned adapted cells are conserved exactly once.
        "adaptation_cells": np.array_equal(
            np.sort(np.asarray(adaptive_result.target_cell_ids, dtype=np.int64)),
            np.sort(_worker_owned_cells(adaptation_view)),
        ),
        "adaptation_cell_owners": np.array_equal(
            np.asarray(adaptive_result.target_cell_owner_ranks, dtype=np.int64),
            _worker_cell_owners(adaptation_view, adaptive_result.target_cell_ids),
        ),
        "migrated_cells": target_view.graph_migration_evidence is not None
        and np.array_equal(
            np.sort(_worker_owned_cells(target_view)),
            np.sort(
                np.asarray(
                    target_view.graph_migration_evidence.target_cell_ids,
                    dtype=np.int64,
                )
            ),
        ),
        "conserved_cells": np.array_equal(
            np.sort(group_adapted_cells), np.unique(group_target_owned_cells)
        )
        and group_target_owned_cells.size == np.unique(group_target_owned_cells).size,
    }
    failed_ancestry = sorted(
        name for name, passed in ancestry_checks.items() if not passed
    )
    if failed_ancestry:
        raise RuntimeError(
            "Rebound writer adaptation lost its pre-graph ancestry or target-view "
            f"authority: {', '.join(failed_ancestry)}."
        )
    return _WriterGeometry(
        adaptation_assembly=adaptation_assembly,
        adaptation_specification=adaptation_specification,
        adaptation_view=adaptation_view,
        adaptive_result=adaptive_result,
        finite_element_graph_evidence=finite_element_graph_evidence,
        pre_graph_adaptive_result=pre_graph_adaptive_result,
        source_graph_plan=source_graph_plan,
        source_manifest=source_manifest,
        source_view=source_view,
        specification=specification,
        target_assembly=target_assembly,
        target_graph_plan=target_graph_plan,
        target_view=target_view,
    )


def _verify_writer_source_authority(
    run: _ColdRankRun,
    source_assembly: MeshAssembly,
    source_part_name: str,
    source_view: OwnerLocalCellGeometry,
) -> None:
    from phydrax.meshing._distribution import _owner_group_fail_with_reasons

    group, profile, rank = run.group, run.profile, run.rank
    allgather = run.allgather
    gather_scalar = run.gather_scalar
    local_source_error = None
    try:
        directory = source_view.owner_directory_data
        if (
            not source_assembly.owner_local
            or source_assembly.local_rank != rank
            or source_part_name != source_view.source_id
            or directory.rank != rank
            or directory.group_id != group.spec.group_id
            or directory.part_count != 3
            or not all(
                (
                    directory.source_manifest_id,
                    directory.source_directory_id,
                    directory.cell_directory_id,
                    directory.vertex_directory_id,
                )
            )
        ):
            raise ValueError(
                "Source assembly lost its compact owner-directory authority."
            )
        owned_ids = np.asarray(source_view.owned_cell_ids, dtype=np.int64)
        if owned_ids.size:
            scope = source_view.scope(2, owned_ids)
            if not np.array_equal(
                np.sort(np.asarray(scope.entity_ids)), np.sort(owned_ids)
            ):
                raise ValueError("Owned-cell scope changed its stable IDs.")
    except Exception as error:
        local_source_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_with_reasons(
        local_source_error, group, f"{_AXIS_NAME}_{profile}_source_authority"
    )
    assembly_ids = np.asarray(
        allgather(
            np.frombuffer(bytes.fromhex(source_assembly.assembly_id), dtype=np.uint8)
        )
    ).reshape((3, -1))
    if not np.all(assembly_ids == assembly_ids[0]):
        raise RuntimeError("Source owners disagree on the global assembly identity.")
    local_measure = float(
        np.sum(
            np.asarray(source_view.cell_measures)[
                np.asarray(source_view.owned, dtype=np.bool_)
            ]
        )
    )
    if (
        abs(
            float(np.sum(gather_scalar(local_measure)))
            - abs(float(np.linalg.det(_CELL_BASIS)))
        )
        > 1.0e-10
    ):
        raise RuntimeError(
            "Owned quotient cell measure differs from the analytic lattice."
        )


class _WriterRestart(NamedTuple):
    content_identity: Any
    domain_measure: float
    field_layouts: Any
    physical: dict[str, Any]
    restart_manifest: FiniteElementRestartManifest
    source_compiled: Any
    source_content_integral_local: float
    source_content_minimum_local: float
    source_content_values: np.ndarray
    source_discretization: Any
    source_identities: Any
    source_values: np.ndarray
    state: FiniteElementAcceptedState
    writer_adaptation: dict[str, Any]
    writer_pre_graph_adaptation: dict[str, Any]


def _write_rank_restart_state(
    run: _ColdRankRun,
    geometry: _WriterGeometry,
) -> _WriterRestart:
    import jax

    import phydrax as phx
    from phydrax.solver._finite_element_schedule import (
        FiniteElementAcceptedState,
        FiniteElementRestartManifest,
    )

    adaptation_view = geometry.adaptation_view
    source_view = geometry.source_view
    target_view = geometry.target_view
    group = run.group
    rank = run.rank
    verify_periodic_adaptation = run.verify_periodic_adaptation

    writer_pre_graph_adaptation = verify_periodic_adaptation(
        adaptation_view, source_view, "fresh-writer-pre-graph-orbit-adaptation"
    )
    writer_adaptation = verify_periodic_adaptation(
        target_view, source_view, "fresh-writer-rebound-orbit-adaptation"
    )
    if source_view.source_value is None:
        raise ValueError("Owner-local FE source lacks its exact authored point root.")
    source_discretization, source_compiled, source_identities, field_layouts = (
        _compile_owner_local_problem(source_view, group, rank)
    )
    if len(source_identities) != 2 or len(field_layouts) != 2:
        raise RuntimeError("Cold FE source plan omitted its P1/P0 identity or layout.")
    source_identity, content_identity = source_identities
    u_layout, content_layout = field_layouts
    domain_measure = abs(
        float(
            np.linalg.det(
                np.asarray(source_view.source_value.domain.cell.vectors, dtype=np.float64)
            )
        )
    )
    physical = _worker_solve_record(source_compiled, source_discretization, source_view)
    source_content_reference = _periodic_p0_content_values(
        source_view, source_discretization
    )
    source_content_full = np.asarray(physical["content_values"], dtype=np.float64)
    if source_content_full.shape != source_content_reference.shape:
        raise RuntimeError(
            "P0 FE mass/source rows differ from the periodic cell rows: "
            f"{source_content_full.shape} != {source_content_reference.shape}."
        )
    content_error = np.abs(source_content_full - source_content_reference)
    if np.max(content_error, initial=0.0) > 2.0e-10:
        source_cell_dofs = np.asarray(
            source_discretization.dof_maps[1].cell_dofs[0], dtype=np.int64
        )[:, 0]
        bad_rows = np.flatnonzero(content_error[source_cell_dofs] > 2.0e-10)
        raise RuntimeError(
            "P0 FE mass/source solution differs from independent periodic cell "
            f"averages on {bad_rows.size}/{source_cell_dofs.size} cells: "
            f"cell_ids={np.asarray(source_view.cell_ids)[bad_rows[:8]].tolist()}, "
            f"owned={np.asarray(source_view.owned)[bad_rows[:8]].tolist()}, "
            f"solved={source_content_full[source_cell_dofs[bad_rows[:8]]].tolist()}, "
            "reference="
            f"{source_content_reference[source_cell_dofs[bad_rows[:8]]].tolist()}."
        )
    source_content_values, source_content_ownership = content_identity.shard_values(
        source_content_full
    )
    source_content_integral_local = _periodic_p0_owner_integral(
        source_view,
        source_discretization,
        content_identity,
        source_content_values,
    )
    source_content_minimum_local = float(
        np.min(np.asarray(source_content_values, dtype=np.float64), initial=np.inf)
    )
    source_values, source_ownership = source_identity.shard_values(physical["values"])
    material_site = phx.equations.MaterialSiteId("steel:integration-site:0")
    materials = phx.equations.MaterialTransaction(
        (
            phx.equations.MaterialState(
                material_site,
                "linear-elastic:steel",
                np.asarray((2.5, 3.5), dtype=np.float64),
                trial=np.asarray((2.5, 3.5), dtype=np.float64),
                state_version=3,
            ),
        )
    )
    state = FiniteElementAcceptedState(
        (source_values, source_content_values),
        np.asarray(0.125, dtype=np.float64),
        7,
        source_view.source_topology_id,
        source_discretization.prepared_id,
        source_compiled.compilation_id,
        field_layouts=field_layouts,
        materials=materials,
        schedule_cursor=3,
        state_version=5,
        field_ownership=(source_ownership, source_content_ownership),
    )
    u_history_name = "accepted-u-history"
    content_history_name = "accepted-content-history"
    clock_history_name = "time-history"
    previous_name = "previous-step"
    rng_name = "rng"
    u_history = source_values
    content_history = source_content_values
    clock_history = np.asarray((0.0, float(np.asarray(state.time))), dtype=np.float64)
    previous_step = np.asarray((0.125,), dtype=np.float64)
    rng = jax.random.key(2026)
    u_history_layout = phx.solver.FiniteElementRestartStateLayout(
        u_history_name,
        phx.solver.FiniteElementRestartStateRole.HISTORY,
        phx.solver.FiniteElementRestartStateAssociation.OWNED_ROWS,
        ownership=source_ownership,
    )
    content_history_layout = phx.solver.FiniteElementRestartStateLayout(
        content_history_name,
        phx.solver.FiniteElementRestartStateRole.HISTORY,
        phx.solver.FiniteElementRestartStateAssociation.OWNED_ROWS,
        ownership=source_content_ownership,
    )
    clock_history_layout = phx.solver.FiniteElementRestartStateLayout(
        clock_history_name,
        phx.solver.FiniteElementRestartStateRole.HISTORY,
        phx.solver.FiniteElementRestartStateAssociation.REPLICATED,
    )
    previous_layout = phx.solver.FiniteElementRestartStateLayout(
        previous_name,
        phx.solver.FiniteElementRestartStateRole.HISTORY,
        phx.solver.FiniteElementRestartStateAssociation.REPLICATED,
    )
    rng_layout = phx.solver.FiniteElementRestartStateLayout(
        rng_name,
        phx.solver.FiniteElementRestartStateRole.RNG,
        phx.solver.FiniteElementRestartStateAssociation.REPLICATED,
        prng_impl=str(jax.random.key_impl(rng)),
    )
    material_layout = phx.solver.FiniteElementRestartStateLayout(
        material_site.key,
        phx.solver.FiniteElementRestartStateRole.MODEL_STATE,
        phx.solver.FiniteElementRestartStateAssociation.REPLICATED,
    )
    restart_manifest = FiniteElementRestartManifest(
        state,
        auxiliary_state=(
            (u_history_name, u_history),
            (content_history_name, content_history),
            (clock_history_name, clock_history),
        ),
        integrator_state=((previous_name, previous_step), (rng_name, rng)),
        auxiliary_layouts=(
            u_history_layout,
            content_history_layout,
            clock_history_layout,
        ),
        integrator_layouts=(previous_layout, rng_layout),
        material_layouts=(material_layout,),
    )
    return _WriterRestart(
        content_identity=content_identity,
        domain_measure=domain_measure,
        field_layouts=field_layouts,
        physical=physical,
        restart_manifest=restart_manifest,
        source_compiled=source_compiled,
        source_content_integral_local=source_content_integral_local,
        source_content_minimum_local=source_content_minimum_local,
        source_content_values=source_content_values,
        source_discretization=source_discretization,
        source_identities=source_identities,
        source_values=source_values,
        state=state,
        writer_adaptation=writer_adaptation,
        writer_pre_graph_adaptation=writer_pre_graph_adaptation,
    )


class _WriterArchives(NamedTuple):
    cone_manifest: FiniteElementRestartManifest
    cone_reference: dict[str, Any]


def _write_rank_archives(
    run: _ColdRankRun,
    geometry: _WriterGeometry,
    state: _WriterRestart,
) -> _WriterArchives:
    from phydrax.meshing._assembly import MeshPartManifest
    from phydrax.meshing._model_codec import write_model_artifact

    adaptation_assembly = geometry.adaptation_assembly
    adaptation_specification = geometry.adaptation_specification
    adaptation_view = geometry.adaptation_view
    field_layouts = state.field_layouts
    pre_graph_adaptive_result = geometry.pre_graph_adaptive_result
    restart_manifest = state.restart_manifest
    source_compiled = state.source_compiled
    source_content_values = state.source_content_values
    source_discretization = state.source_discretization
    source_graph_plan = geometry.source_graph_plan
    source_identities = state.source_identities
    source_manifest = geometry.source_manifest
    source_values = state.source_values
    source_view = geometry.source_view
    specification = geometry.specification
    target_assembly = geometry.target_assembly
    target_graph_plan = geometry.target_graph_plan
    target_view = geometry.target_view
    archive = run.archive
    cone_archive = run.cone_archive
    group = run.group
    rank = run.rank

    composition = _source_composition(
        source_view,
        source_manifest,
        restart_manifest,
        field_layouts,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
        archive_safe=True,
    )
    write_model_artifact(archive, composition, limits=None)
    from .cold_fe_cone_writer import write_physical_cone_restart

    cone_manifest, _, _ = write_physical_cone_restart(
        cone_archive,
        source_view,
        source_manifest,
        source_discretization,
        source_compiled,
        source_identities,
        field_layouts,
        (source_values, source_content_values),
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
        group=group,
        rank=rank,
    )
    from .cold_fe_cone_reader import continue_cone_restart

    cone_live_composition = _source_composition(
        source_view,
        source_manifest,
        cone_manifest,
        field_layouts,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
    )
    _, cone_adapted_compiled, cone_adapted_identities, _ = _compile_owner_local_problem(
        adaptation_view, group, rank
    )
    _, cone_target_compiled, cone_target_identities, _ = _compile_owner_local_problem(
        target_view, group, rank
    )
    cone_reference = continue_cone_restart(
        cone_live_composition,
        cone_manifest,
        source_view,
        adaptation_view,
        target_view,
        source_compiled,
        cone_adapted_compiled,
        cone_target_compiled,
        source_identities,
        cone_adapted_identities,
        cone_target_identities,
        pre_graph_adaptive_result,
        target_view.graph_migration_evidence,
        group,
        _cold_placement_entries(
            cone_live_composition,
            MeshPartManifest.from_part(adaptation_assembly.parts[0]),
        ),
        _cold_placement_entries(
            cone_live_composition,
            MeshPartManifest.from_part(target_assembly.parts[0]),
        ),
        (
            "mesh/source",
            "mesh/specification",
            "mesh/adaptation-specification",
            "mesh/source-graph-plan",
            "mesh/target-graph-plan",
        ),
        rank=rank,
    )
    return _WriterArchives(
        cone_manifest=cone_manifest,
        cone_reference=cone_reference,
    )


class _WriterPhysicalBalance(NamedTuple):
    source_content_absolute_integral: float
    source_content_integral: float
    source_content_maximum: float
    source_content_maximum_by_rank: np.ndarray
    source_content_minimum: float
    source_content_minimum_by_rank: np.ndarray
    source_content_rounding_bound: float
    source_integral: float
    source_minimum: float
    source_placement: np.ndarray


def _verify_writer_physical_balance(
    run: _ColdRankRun,
    state: _WriterRestart,
    geometry: _WriterGeometry,
) -> _WriterPhysicalBalance:
    content_identity = state.content_identity
    domain_measure = state.domain_measure
    physical = state.physical
    source_content_integral_local = state.source_content_integral_local
    source_content_minimum_local = state.source_content_minimum_local
    source_content_values = state.source_content_values
    source_discretization = state.source_discretization
    source_view = geometry.source_view
    gather_rows = run.gather_rows
    gather_scalar = run.gather_scalar

    source_placement = gather_rows(
        (
            int(np.asarray(source_view.owned_cell_ids).size),
            int(np.asarray(source_view.cell_ids).size),
            int(source_discretization.dof_maps[0].global_dof_count),
        )
    )
    source_integral = float(np.sum(gather_scalar(physical["physical_integral"])))
    source_content_integral = float(np.sum(gather_scalar(source_content_integral_local)))
    source_content_absolute_integral = float(
        np.sum(
            gather_scalar(
                _periodic_p0_owner_integral(
                    source_view,
                    source_discretization,
                    content_identity,
                    np.abs(np.asarray(source_content_values, dtype=np.float64)),
                )
            )
        )
    )
    source_content_rounding_bound = (
        16.0
        * np.finfo(np.float64).eps
        * max(1.0, source_content_absolute_integral)
        * max(1, int(np.sum(source_placement[:, 0])) + 8)
    )
    source_content_minimum_by_rank = gather_scalar(source_content_minimum_local)
    source_content_maximum_by_rank = gather_scalar(
        float(
            np.max(np.asarray(source_content_values, dtype=np.float64), initial=-np.inf)
        )
    )
    source_content_minimum = float(np.min(source_content_minimum_by_rank, initial=np.inf))
    source_content_maximum = float(
        np.max(source_content_maximum_by_rank, initial=-np.inf)
    )
    source_minimum = float(
        np.min(
            gather_scalar(
                np.inf if physical["minimum_value"] is None else physical["minimum_value"]
            )
        )
    )
    source_checks = {
        "owned_placement": not np.any(source_placement[:2, 0] <= 0),
        "empty_rank_dofs": source_placement[2, 0] == 0,
        "p1_integral": abs(source_integral - domain_measure)
        <= 2.0e-9 * max(1.0, abs(domain_measure)),
        "p0_integral": abs(source_content_integral) <= source_content_rounding_bound,
        "p1_positive": source_minimum > 0.0,
        "p0_finite": np.isfinite(source_content_minimum)
        and np.isfinite(source_content_maximum),
        "p0_nonconstant": source_content_maximum - source_content_minimum > 1.0e-8,
    }
    failed_source_checks = sorted(
        name for name, passed in source_checks.items() if not passed
    )
    if failed_source_checks:
        raise RuntimeError(
            "Native source FE state failed its placement or P1/P0 physical "
            f"oracle: {', '.join(failed_source_checks)} (placement="
            f"{source_placement.tolist()}, p1_integral={source_integral!r}, "
            f"domain_measure={domain_measure!r}, "
            f"p0_integral={source_content_integral!r}, "
            f"p0_bound={source_content_rounding_bound!r})."
        )
    return _WriterPhysicalBalance(
        source_content_absolute_integral=source_content_absolute_integral,
        source_content_integral=source_content_integral,
        source_content_maximum=source_content_maximum,
        source_content_maximum_by_rank=source_content_maximum_by_rank,
        source_content_minimum=source_content_minimum,
        source_content_minimum_by_rank=source_content_minimum_by_rank,
        source_content_rounding_bound=source_content_rounding_bound,
        source_integral=source_integral,
        source_minimum=source_minimum,
        source_placement=source_placement,
    )


def _writer_rank_record(
    run: _ColdRankRun,
    geometry: _WriterGeometry,
    archives: _WriterArchives,
    state: _WriterRestart,
    balance: _WriterPhysicalBalance,
) -> dict[str, Any]:
    gather_scalar = run.gather_scalar
    phase = "write"

    return {
        "phase": phase,
        "profile_key": run.profile,
        "rank": run.rank,
        "pid": os.getpid(),
        "source_id": geometry.source_view.source_value.source_id,
        "source_revision": geometry.source_view.source_value.source_revision,
        "source_view_id": geometry.source_view.local_view_id,
        "source_manifest_id": geometry.source_manifest.manifest_id,
        "specification_id": geometry.specification.specification_id,
        "adaptation_specification_id": geometry.adaptation_specification.specification_id,
        "adaptation_view_id": geometry.adaptation_view.local_view_id,
        "adapted_topology_id": geometry.adaptive_result.target_topology_id,
        "adapted_geometry_id": geometry.adaptive_result.target_geometry_id,
        "adaptive_result_id": geometry.adaptive_result.result_id,
        "pre_graph_adaptive_result_id": geometry.pre_graph_adaptive_result.result_id,
        "adaptive_lineage_id": (
            None
            if geometry.adaptive_result.lineage is None
            else geometry.adaptive_result.lineage.lineage_id
        ),
        "pre_graph_lineage_id": (
            None
            if geometry.pre_graph_adaptive_result.lineage is None
            else geometry.pre_graph_adaptive_result.lineage.lineage_id
        ),
        "adaptive_vertex_transfer_id": (
            None
            if geometry.adaptive_result.vertex_transfer is None
            else geometry.adaptive_result.vertex_transfer.transfer_id
        ),
        "pre_graph_vertex_transfer_id": (
            None
            if geometry.pre_graph_adaptive_result.vertex_transfer is None
            else geometry.pre_graph_adaptive_result.vertex_transfer.transfer_id
        ),
        "finite_element_graph_evidence_id": geometry.finite_element_graph_evidence.evidence_id,
        "finite_element_graph_result_id": geometry.finite_element_graph_evidence.result.result_id,
        "finite_element_graph_plan_id": geometry.finite_element_graph_evidence.result.plan_id,
        "finite_element_graph_owner_directory_id": (
            geometry.finite_element_graph_evidence.owner_directory_id
        ),
        "source_graph_plan_id": geometry.source_graph_plan.plan_id,
        "target_graph_plan_id": geometry.target_graph_plan.plan_id,
        "source_topology_id": geometry.source_manifest.source_topology_id,
        "source_geometry_id": geometry.source_manifest.source_geometry_id,
        "source_state_id": state.state.accepted_id,
        "restart_manifest_id": state.restart_manifest.manifest_id,
        "accepted_time": float(np.asarray(state.state.time)),
        "accepted_step": int(state.state.step),
        "source_owned_cell_counts": balance.source_placement[:, 0].tolist(),
        "source_resident_cell_counts": balance.source_placement[:, 1].tolist(),
        "source_dof_counts": balance.source_placement[:, 2].tolist(),
        "source_content_integral": balance.source_content_integral,
        "source_content_absolute_integral": balance.source_content_absolute_integral,
        "source_content_rounding_bound": balance.source_content_rounding_bound,
        "source_content_minimum": balance.source_content_minimum,
        "source_content_maximum": balance.source_content_maximum,
        "source_content_minimum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in balance.source_content_minimum_by_rank
        ],
        "source_content_maximum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in balance.source_content_maximum_by_rank
        ],
        "source_field_layout_ids": [layout.layout_id for layout in state.field_layouts],
        "source_identity_plan_ids": [
            identity.plan_id for identity in state.source_identities
        ],
        "source_integral": balance.source_integral,
        "domain_measure": state.domain_measure,
        "positive_state_minimum": balance.source_minimum,
        "source_residual_norm": float(
            np.max(gather_scalar(state.physical["residual_norm"]))
        ),
        "periodic_adaptation_transfer": state.writer_adaptation,
        "periodic_pre_graph_adaptation_transfer": state.writer_pre_graph_adaptation,
        "archive_bytes": run.archive.stat().st_size,
        "cone_archive_bytes": run.cone_archive.stat().st_size,
        "cone_restart_manifest_id": archives.cone_manifest.manifest_id,
        "cone_uninterrupted": archives.cone_reference,
    }


def _read_owner_local_rank(run: _ColdRankRun, /) -> dict[str, Any]:
    loaded = _load_archived_rank_roots(run)
    geometry = _prepare_restored_rank_geometry(run, loaded)
    source = _prepare_restored_rank_source(run, loaded, geometry)
    transaction = _prepare_rank_rebind(source, geometry, loaded)
    cone = _continue_archived_rank_cone(run, source, transaction, loaded, geometry)
    migration = _commit_rank_migration(run, transaction, source, geometry, loaded)
    placement = _verify_migrated_rank_placement(run, source, geometry, migration)
    identities = _verify_rank_field_transfer_identity(
        source, geometry, migration, placement
    )
    balance = _verify_rebound_rank_balance(
        run, migration, identities, placement, source, geometry
    )
    history = _verify_rebound_rank_history(
        run, transaction, migration, source, placement, loaded, geometry, balance
    )
    solver = _rank_next_step_program(run, source, balance, geometry)
    advance = _advance_rebound_rank(
        run, transaction, migration, source, history, solver, balance, placement
    )
    live_family_archive = _write_split_live_family_state(
        geometry.target_assembly,
        advance.next_restart_manifest,
        loaded.specification,
        loaded.adaptation_specification,
        loaded.source_graph_plan,
        loaded.target_graph_plan,
        run.group,
        run.rank,
        run.archive_root / f"{run.profile}-live-rank-{run.rank}.phx",
    )
    return _reader_rank_record(
        run,
        loaded,
        geometry,
        migration,
        cone,
        identities,
        balance,
        source,
        live_family_archive,
        transaction,
        advance,
        solver,
    )


class _ReaderArchive(NamedTuple):
    adaptation_specification: SurfaceMeshingSpec
    archived_source_entry: Any
    composition: Any
    restart_manifest: FiniteElementRestartManifest
    source_graph_plan: GraphPartitionPlan
    specification: SurfaceMeshingSpec
    stored_state: FiniteElementAcceptedState
    target_graph_plan: GraphPartitionPlan


def _load_archived_rank_roots(
    run: _ColdRankRun,
) -> _ReaderArchive:
    from phydrax.graph._partition import GraphPartitionPlan
    from phydrax.lifecycle import Composition
    from phydrax.meshing._contracts import SurfaceMeshingSpec
    from phydrax.meshing._model_codec import read_model_artifact
    from phydrax.meshing.providers._native_periodic import NativePeriodicSource
    from phydrax.solver._finite_element_schedule import (
        FiniteElementAcceptedState,
        FiniteElementRestartManifest,
    )

    archive = run.archive

    composition = read_model_artifact(
        archive,
        expected_type=Composition,
        restore=_restore_composition,
        limits=None,
    )
    specification_entry = composition.entry("mesh/specification")
    adaptation_specification_entry = composition.entry("mesh/adaptation-specification")
    source_graph_plan_entry = composition.entry("mesh/source-graph-plan")
    target_graph_plan_entry = composition.entry("mesh/target-graph-plan")
    specification = specification_entry.value
    adaptation_specification = adaptation_specification_entry.value
    source_graph_plan = source_graph_plan_entry.value
    target_graph_plan = target_graph_plan_entry.value
    if (
        not isinstance(specification, SurfaceMeshingSpec)
        or specification.size_controls
        or specification_entry.entry_id != "mesh/specification"
        or specification_entry.structure_id != specification.specification_id
        or specification_entry.revision_id != specification.specification_id
        or specification_entry.semantics_id != "native-periodic-surface-specification"
        or not isinstance(adaptation_specification, SurfaceMeshingSpec)
        or not adaptation_specification.size_controls
        or adaptation_specification_entry.entry_id != "mesh/adaptation-specification"
        or adaptation_specification_entry.structure_id
        != adaptation_specification.specification_id
        or adaptation_specification_entry.revision_id
        != adaptation_specification.specification_id
        or adaptation_specification_entry.semantics_id
        != "native-periodic-adaptation-surface-specification"
        or not isinstance(source_graph_plan, GraphPartitionPlan)
        or source_graph_plan_entry.entry_id != "mesh/source-graph-plan"
        or source_graph_plan_entry.structure_id != source_graph_plan.plan_id
        or source_graph_plan_entry.revision_id != source_graph_plan.plan_id
        or source_graph_plan_entry.semantics_id != "native-periodic-source-graph-plan"
        or not isinstance(target_graph_plan, GraphPartitionPlan)
        or target_graph_plan_entry.entry_id != "mesh/target-graph-plan"
        or target_graph_plan_entry.structure_id != target_graph_plan.plan_id
        or target_graph_plan_entry.revision_id != target_graph_plan.plan_id
        or target_graph_plan_entry.semantics_id
        != "native-periodic-repartition-graph-plan"
    ):
        raise TypeError(
            "Cold FE archive lost typed base/adaptation specification or graph-plan roots."
        )
    source_roots = tuple(
        entry
        for entry in composition.entries
        if isinstance(entry.value, NativePeriodicSource)
    )
    if len(source_roots) != 1:
        raise ValueError(
            "Cold FE archive must contain one exact NativePeriodicSource root."
        )
    archived_source_entry = source_roots[0]
    stored_state_entry = composition.entry("solver/state")
    stored_restart_entry = composition.entry("solver/restart-manifest")
    stored_state = stored_state_entry.value
    restart_manifest = stored_restart_entry.value
    if (
        not isinstance(stored_state, FiniteElementAcceptedState)
        or not isinstance(restart_manifest, FiniteElementRestartManifest)
        or stored_state.accepted_id != restart_manifest.state.accepted_id
        or stored_state.accepted_id != stored_state_entry.revision_id
    ):
        raise TypeError(
            "Cold FE archive lost its exact accepted state or typed restart manifest."
        )
    return _ReaderArchive(
        adaptation_specification=adaptation_specification,
        archived_source_entry=archived_source_entry,
        composition=composition,
        restart_manifest=restart_manifest,
        source_graph_plan=source_graph_plan,
        specification=specification,
        stored_state=stored_state,
        target_graph_plan=target_graph_plan,
    )


class _ReaderGeometry(NamedTuple):
    adaptation_manifest: MeshPartManifest
    adaptation_view: OwnerLocalCellGeometry
    adaptive_result: Any
    finite_element_graph_evidence: Any
    pre_graph_adaptive_result: Any
    reader_adaptation: dict[str, Any]
    reader_pre_graph_adaptation: dict[str, Any]
    source_manifest: MeshPartManifest
    source_view: OwnerLocalCellGeometry
    target_assembly: MeshAssembly
    target_manifest: MeshPartManifest
    target_view: OwnerLocalCellGeometry


def _prepare_restored_rank_geometry(
    run: _ColdRankRun,
    loaded: _ReaderArchive,
) -> _ReaderGeometry:
    from phydrax.discretization._view_support import OwnerLocalCellGeometry
    from phydrax.meshing._assembly import MeshPartManifest
    from phydrax.meshing._distribution import OwnerLocalGraphPartitionEvidence

    adaptation_specification = loaded.adaptation_specification
    archived_source_entry = loaded.archived_source_entry
    source_graph_plan = loaded.source_graph_plan
    specification = loaded.specification
    target_graph_plan = loaded.target_graph_plan
    group = run.group
    profile = run.profile
    verify_periodic_adaptation = run.verify_periodic_adaptation

    (
        source_assembly,
        adaptation_assembly,
        target_assembly,
        source_view,
        adaptation_view,
        target_view,
        current_specification,
        current_adaptation_specification,
        current_source_graph_plan,
        current_target_graph_plan,
        finite_element_graph_evidence,
        adaptive_result,
        pre_graph_adaptive_result,
    ) = _owner_local_views(
        group,
        profile,
        authored_source=archived_source_entry.value,
        authored_specification=specification,
        authored_adaptation_specification=adaptation_specification,
        source_graph_plan=source_graph_plan,
        target_graph_plan=target_graph_plan,
    )
    source_part = source_assembly.parts[0]
    adaptation_part = adaptation_assembly.parts[0]
    target_part = target_assembly.parts[0]
    if any(
        not isinstance(view, OwnerLocalCellGeometry)
        for view in (source_view, adaptation_view, target_view)
    ):
        raise TypeError(
            "Cold FE replay did not rebuild all compact owner-local geometry views."
        )
    if not (
        source_view.source_value
        is adaptation_view.source_value
        is target_view.source_value
    ):
        raise RuntimeError(
            "Fresh base, adapted, and target views do not share the archived source root."
        )
    if (
        current_specification.specification_id != specification.specification_id
        or current_adaptation_specification.specification_id
        != adaptation_specification.specification_id
        or current_specification.scope.source_id != archived_source_entry.value.source_id
        or current_adaptation_specification.scope.source_id
        != archived_source_entry.value.source_id
        or current_specification.scope.source_revision
        != archived_source_entry.value.source_revision
        or current_adaptation_specification.scope.source_revision
        != archived_source_entry.value.source_revision
        or current_source_graph_plan.plan_id != source_graph_plan.plan_id
        or current_target_graph_plan.plan_id != target_graph_plan.plan_id
        or not isinstance(finite_element_graph_evidence, OwnerLocalGraphPartitionEvidence)
        or finite_element_graph_evidence.source_view_id != adaptation_view.local_view_id
        or finite_element_graph_evidence.owner_directory_id
        != adaptation_view.distribution_id
        or finite_element_graph_evidence.result.plan_id != target_graph_plan.plan_id
        or finite_element_graph_evidence.result.result_id is None
        or adaptive_result is not target_view.adaptive_result
        or pre_graph_adaptive_result is not adaptation_view.adaptive_result
        or adaptive_result.source_topology_id
        != pre_graph_adaptive_result.source_topology_id
        or adaptive_result.target_topology_id
        != pre_graph_adaptive_result.target_topology_id
        or adaptive_result.specification_id != pre_graph_adaptive_result.specification_id
        or adaptive_result.transition_id != pre_graph_adaptive_result.transition_id
        or (
            None
            if adaptive_result.lineage is None
            else adaptive_result.lineage.lineage_id
        )
        != (
            None
            if pre_graph_adaptive_result.lineage is None
            else pre_graph_adaptive_result.lineage.lineage_id
        )
        or (
            None
            if adaptive_result.vertex_transfer is None
            else adaptive_result.vertex_transfer.transfer_id
        )
        != (
            None
            if pre_graph_adaptive_result.vertex_transfer is None
            else pre_graph_adaptive_result.vertex_transfer.transfer_id
        )
        or (
            None
            if adaptive_result.vertex_stencil is None
            else adaptive_result.vertex_stencil.stencil_id
        )
        != (
            None
            if pre_graph_adaptive_result.vertex_stencil is None
            else pre_graph_adaptive_result.vertex_stencil.stencil_id
        )
        or adaptive_result.source_topology_id != source_view.source_topology_id
        or adaptive_result.target_topology_id != target_view.source_topology_id
        or adaptive_result.specification_id != adaptation_specification.specification_id
        or adaptive_result.target_local_view_id != target_view.local_view_id
        or adaptive_result.target_distribution_id != target_view.distribution_id
        or adaptive_result.target_owner_directory_id != target_view.distribution_id
        # The rebound result keeps the adaptation's owned rows; the repartitioned
        # view owns the migration target rows (views also carry halo cells).
        or not np.array_equal(
            np.sort(np.asarray(adaptive_result.target_cell_ids, dtype=np.int64)),
            np.sort(_worker_owned_cells(adaptation_view)),
        )
        or not np.array_equal(
            np.asarray(adaptive_result.target_cell_owner_ranks, dtype=np.int64),
            _worker_cell_owners(adaptation_view, adaptive_result.target_cell_ids),
        )
        or target_view.graph_migration_evidence is None
        or not np.array_equal(
            np.sort(_worker_owned_cells(target_view)),
            np.sort(
                np.asarray(
                    target_view.graph_migration_evidence.target_cell_ids,
                    dtype=np.int64,
                )
            ),
        )
    ):
        raise RuntimeError(
            "Fresh owner-local replay changed a typed request, adaptation, or FE graph identity."
        )
    source_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_reader_source_directory"
    )
    adaptation_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_reader_adaptation_directory"
    )
    target_view.require_owner_directory_current(
        group, axis_name=f"{_AXIS_NAME}_{profile}_reader_target_directory"
    )
    reader_pre_graph_adaptation = verify_periodic_adaptation(
        adaptation_view,
        source_view,
        "fresh-reader-pre-graph-orbit-adaptation-after-restore",
    )
    reader_adaptation = verify_periodic_adaptation(
        target_view, source_view, "fresh-reader-rebound-orbit-adaptation-after-restore"
    )
    source_manifest = MeshPartManifest.from_part(source_part)
    adaptation_manifest = MeshPartManifest.from_part(adaptation_part)
    target_manifest = MeshPartManifest.from_part(target_part)
    _verify_rank_archive_authority(
        loaded,
        source_view,
        adaptive_result,
        source_manifest,
        adaptation_manifest,
        target_manifest,
    )
    return _ReaderGeometry(
        adaptation_manifest=adaptation_manifest,
        adaptation_view=adaptation_view,
        adaptive_result=adaptive_result,
        finite_element_graph_evidence=finite_element_graph_evidence,
        pre_graph_adaptive_result=pre_graph_adaptive_result,
        reader_adaptation=reader_adaptation,
        reader_pre_graph_adaptation=reader_pre_graph_adaptation,
        source_manifest=source_manifest,
        source_view=source_view,
        target_assembly=target_assembly,
        target_manifest=target_manifest,
        target_view=target_view,
    )


def _verify_rank_archive_authority(
    loaded: _ReaderArchive,
    source_view: OwnerLocalCellGeometry,
    adaptive_result: OwnerLocalPeriodicAdaptiveResult,
    source_manifest: MeshPartManifest,
    adaptation_manifest: MeshPartManifest,
    target_manifest: MeshPartManifest,
) -> None:
    archived_source_entry = loaded.archived_source_entry
    specification = loaded.specification
    adaptation_specification = loaded.adaptation_specification
    composition = loaded.composition
    stored_state = loaded.stored_state
    if (
        archived_source_entry.value is not source_view.source_value
        or archived_source_entry.entry_id != "mesh/source"
        or archived_source_entry.structure_id != source_view.source_mesh_id
        or archived_source_entry.revision_id != source_view.source_revision
        or archived_source_entry.semantics_id != source_view.source_value.binding_id
        or specification.scope.source_id != source_view.source_id
        or specification.scope.source_revision != source_view.source_revision
        or adaptation_specification.scope.source_id != source_view.source_id
        or adaptation_specification.scope.source_revision != source_view.source_revision
        or composition.value("mesh/topology") != _mesh_manifest_recipe(source_manifest)
        or composition.value("mesh/geometry") != _mesh_manifest_recipe(source_manifest)
        or stored_state.topology_id != source_view.source_topology_id
        or source_manifest.distribution_id != source_view.distribution_id
        or adaptation_manifest.source_topology_id != adaptive_result.target_topology_id
        or adaptation_manifest.source_geometry_id != adaptive_result.target_geometry_id
        or target_manifest.source_topology_id != adaptation_manifest.source_topology_id
        or target_manifest.source_geometry_id != adaptation_manifest.source_geometry_id
    ):
        raise RuntimeError(
            "Fresh source or adapted geometry differs from the archived periodic evidence."
        )


class _ReaderSource(NamedTuple):
    adaptation_compiled: Any
    adaptation_content_identity: Any
    adaptation_discretization: Any
    adaptation_identities: Any
    adaptation_u_identity: Any
    domain_measure: float
    source_cell_count: int
    source_compiled: Any
    source_composition: Any
    source_content_absolute_integral: float
    source_content_identity: Any
    source_content_integral: float
    source_content_maximum: float
    source_content_maximum_by_rank: np.ndarray
    source_content_minimum: float
    source_content_minimum_by_rank: np.ndarray
    source_content_rounding_bound: float
    source_identities: Any
    source_integral: float
    source_layouts: Any
    source_placement: np.ndarray
    source_restore_error: float
    source_u_identity: Any
    target_compiled: Any
    target_content_identity: Any
    target_discretization: Any
    target_identities: Any
    target_layouts: Any
    target_placement: np.ndarray
    target_u_identity: Any


def _prepare_restored_rank_source(
    run: _ColdRankRun,
    loaded: _ReaderArchive,
    geometry: _ReaderGeometry,
) -> _ReaderSource:
    adaptation_specification = loaded.adaptation_specification
    adaptation_view = geometry.adaptation_view
    restart_manifest = loaded.restart_manifest
    source_graph_plan = loaded.source_graph_plan
    source_manifest = geometry.source_manifest
    source_view = geometry.source_view
    specification = loaded.specification
    stored_state = loaded.stored_state
    target_graph_plan = loaded.target_graph_plan
    target_manifest = geometry.target_manifest
    target_view = geometry.target_view
    gather_rows = run.gather_rows
    gather_scalar = run.gather_scalar
    group = run.group
    rank = run.rank

    source_discretization, source_compiled, source_identities, source_layouts = (
        _compile_owner_local_problem(source_view, group, rank)
    )
    (
        adaptation_discretization,
        adaptation_compiled,
        adaptation_identities,
        adaptation_layouts,
    ) = _compile_owner_local_problem(adaptation_view, group, rank)
    target_discretization, target_compiled, target_identities, target_layouts = (
        _compile_owner_local_problem(target_view, group, rank)
    )
    if (
        len(source_identities) != 2
        or len(adaptation_identities) != 2
        or len(target_identities) != 2
        or len(source_layouts) != 2
        or len(adaptation_layouts) != 2
        or len(target_layouts) != 2
        or tuple(layout.layout_id for layout in source_layouts)
        != tuple(layout.layout_id for layout in stored_state.field_layouts)
        or tuple(layout.layout_id for layout in source_layouts)
        != tuple(layout.layout_id for layout in target_layouts)
        or stored_state.prepared_id != source_discretization.prepared_id
        or stored_state.compilation_id != source_compiled.compilation_id
        or restart_manifest.state.prepared_id != source_discretization.prepared_id
    ):
        raise RuntimeError(
            "Fresh owner-local FE plans changed archived P1/P0 field identities."
        )
    source_u_identity, source_content_identity = source_identities
    adaptation_u_identity, adaptation_content_identity = adaptation_identities
    target_u_identity, target_content_identity = target_identities
    domain_measure = abs(
        float(
            np.linalg.det(
                np.asarray(source_view.source_value.domain.cell.vectors, dtype=np.float64)
            )
        )
    )
    source_physical, stored_content_values, source_restore_error = (
        _verify_restored_source_field_values(
            source_view,
            source_discretization,
            source_compiled,
            source_u_identity,
            source_content_identity,
            stored_state,
        )
    )
    source_integral = float(np.sum(gather_scalar(source_physical["physical_integral"])))
    source_content_integral = float(
        np.sum(
            gather_scalar(
                _periodic_p0_owner_integral(
                    source_view,
                    source_discretization,
                    source_content_identity,
                    stored_content_values,
                )
            )
        )
    )
    source_content_absolute_integral = float(
        np.sum(
            gather_scalar(
                _periodic_p0_owner_integral(
                    source_view,
                    source_discretization,
                    source_content_identity,
                    np.abs(stored_content_values),
                )
            )
        )
    )
    source_content_minimum_by_rank = gather_scalar(
        float(np.min(stored_content_values, initial=np.inf))
    )
    source_content_maximum_by_rank = gather_scalar(
        float(np.max(stored_content_values, initial=-np.inf))
    )
    source_content_minimum = float(np.min(source_content_minimum_by_rank, initial=np.inf))
    source_content_maximum = float(
        np.max(source_content_maximum_by_rank, initial=-np.inf)
    )
    source_minimum = float(
        np.min(
            gather_scalar(
                np.inf
                if source_physical["minimum_value"] is None
                else source_physical["minimum_value"]
            )
        )
    )
    source_placement = gather_rows(
        (
            int(np.asarray(source_view.owned_cell_ids).size),
            int(np.asarray(source_view.cell_ids).size),
            int(source_discretization.dof_maps[0].global_dof_count),
        )
    )
    target_placement = gather_rows(
        (
            int(np.asarray(target_view.owned_cell_ids).size),
            int(np.asarray(target_view.cell_ids).size),
            int(target_discretization.dof_maps[0].global_dof_count),
        )
    )
    source_cell_count = int(np.sum(source_placement[:, 0]))
    source_content_rounding_bound = (
        16.0
        * np.finfo(np.float64).eps
        * max(1.0, source_content_absolute_integral)
        * max(1, source_cell_count + 8)
    )
    if (
        source_restore_error > 2.0e-9
        or abs(source_integral - domain_measure) > 2.0e-9 * max(1.0, abs(domain_measure))
        or abs(source_content_integral) > source_content_rounding_bound
        or source_minimum <= 0.0
        or not np.isfinite(source_content_minimum)
        or not np.isfinite(source_content_maximum)
        or source_content_maximum - source_content_minimum <= 1.0e-8
        or np.any(source_placement[:2, 0] <= 0)
        or source_placement[2, 0] != 0
        or np.any(target_placement[:2, 0] != 0)
        or target_placement[2, 0] <= 0
        or source_view.distribution_id == target_view.distribution_id
        or source_manifest.source_topology_id == target_manifest.source_topology_id
        or source_manifest.source_geometry_id == target_manifest.source_geometry_id
    ):
        raise RuntimeError(
            "Fresh owner-local FE placement or source P1/P0 oracle changed."
        )
    source_composition = _source_composition(
        source_view,
        source_manifest,
        restart_manifest,
        source_layouts,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
    )
    return _ReaderSource(
        adaptation_compiled=adaptation_compiled,
        adaptation_content_identity=adaptation_content_identity,
        adaptation_discretization=adaptation_discretization,
        adaptation_identities=adaptation_identities,
        adaptation_u_identity=adaptation_u_identity,
        domain_measure=domain_measure,
        source_cell_count=source_cell_count,
        source_compiled=source_compiled,
        source_composition=source_composition,
        source_content_absolute_integral=source_content_absolute_integral,
        source_content_identity=source_content_identity,
        source_content_integral=source_content_integral,
        source_content_maximum=source_content_maximum,
        source_content_maximum_by_rank=source_content_maximum_by_rank,
        source_content_minimum=source_content_minimum,
        source_content_minimum_by_rank=source_content_minimum_by_rank,
        source_content_rounding_bound=source_content_rounding_bound,
        source_identities=source_identities,
        source_integral=source_integral,
        source_layouts=source_layouts,
        source_placement=source_placement,
        source_restore_error=source_restore_error,
        source_u_identity=source_u_identity,
        target_compiled=target_compiled,
        target_content_identity=target_content_identity,
        target_discretization=target_discretization,
        target_identities=target_identities,
        target_layouts=target_layouts,
        target_placement=target_placement,
        target_u_identity=target_u_identity,
    )


def _verify_restored_source_field_values(
    source_view: OwnerLocalCellGeometry,
    source_discretization: Any,
    source_compiled: Any,
    source_u_identity: Any,
    source_content_identity: Any,
    stored_state: FiniteElementAcceptedState,
) -> tuple[dict[str, Any], np.ndarray, float]:
    source_physical = _worker_solve_record(
        source_compiled, source_discretization, source_view
    )
    expected_source_values, _ = source_u_identity.shard_values(source_physical["values"])
    expected_source_content_reference = _periodic_p0_content_values(
        source_view, source_discretization
    )
    expected_source_content_full = np.asarray(
        source_physical["content_values"], dtype=np.float64
    )
    if (
        expected_source_content_full.shape != expected_source_content_reference.shape
        or np.max(
            np.abs(expected_source_content_full - expected_source_content_reference),
            initial=0.0,
        )
        > 2.0e-10
    ):
        raise RuntimeError(
            "Fresh P0 mass/source solve differs from independent periodic cell averages."
        )
    expected_source_content, _ = source_content_identity.shard_values(
        expected_source_content_full
    )
    stored_u_values = np.asarray(stored_state.fields[0], dtype=np.float64)
    stored_content_values = np.asarray(stored_state.fields[1], dtype=np.float64)
    expected_source_values_np = np.asarray(expected_source_values, dtype=np.float64)
    expected_source_content_np = np.asarray(expected_source_content, dtype=np.float64)
    if (
        stored_u_values.shape != expected_source_values_np.shape
        or stored_content_values.shape != expected_source_content_np.shape
    ):
        raise RuntimeError(
            "Restored FE state rows differ from rebuilt P1/P0 identity plans."
        )
    source_u_restore_error = float(
        np.max(np.abs(stored_u_values - expected_source_values_np), initial=0.0)
    )
    source_content_restore_error = float(
        np.max(np.abs(stored_content_values - expected_source_content_np), initial=0.0)
    )
    source_restore_error = max(source_u_restore_error, source_content_restore_error)
    return source_physical, stored_content_values, source_restore_error


class _ReaderTransaction(NamedTuple):
    adaptation_auxiliary_layouts: Any
    adaptation_reprepared_entries: Any
    auxiliary_entry_ids: tuple[tuple[str, str], ...]
    clock_history_name: str
    content_history_name: str
    field_entry_ids: tuple[tuple[str, str], ...]
    integrator_entry_ids: tuple[tuple[str, str], ...]
    integrator_layouts: Any
    material_layouts: Any
    migration: OwnerLocalGraphMigrationEvidence
    previous_name: str
    retained_mesh_entry_ids: tuple[str, ...]
    rng_name: str
    target_auxiliary_layouts: Any
    target_reprepared_entries: Any
    transaction: Any
    u_history_name: str


def _prepare_rank_rebind(
    source: _ReaderSource,
    geometry: _ReaderGeometry,
    loaded: _ReaderArchive,
) -> _ReaderTransaction:
    import phydrax as phx
    from phydrax.solver._finite_element_adaptivity import FiniteElementTopologyTransaction

    adaptation_identities = source.adaptation_identities
    adaptation_manifest = geometry.adaptation_manifest
    adaptation_view = geometry.adaptation_view
    restart_manifest = loaded.restart_manifest
    source_composition = source.source_composition
    target_graph_plan = loaded.target_graph_plan
    target_identities = source.target_identities
    target_manifest = geometry.target_manifest
    target_view = geometry.target_view

    def placement_entries(manifest: Any, /) -> tuple[Any, Any]:
        return _cold_placement_entries(source_composition, manifest)

    # The supported FE route mirrors the mesh route: the accepted state adapts on
    # the source placement, then the adapted state repartitions onto the target
    # placement through the FE-weighted graph migration.
    adaptation_reprepared_entries = placement_entries(adaptation_manifest)
    target_reprepared_entries = placement_entries(target_manifest)
    migration = target_view.graph_migration_evidence
    if migration is None:
        raise RuntimeError(
            "Current target view omitted its identity-bound graph migration evidence."
        )
    if (
        migration.result.plan_id != target_graph_plan.plan_id
        or migration.result.result_id is None
        or migration.source_directory_id != adaptation_view.distribution_id
        or migration.target_directory_id != target_view.distribution_id
    ):
        raise RuntimeError(
            "Current target migration evidence differs from its archived graph plan."
        )
    auxiliary_layouts = restart_manifest.auxiliary_layouts
    integrator_layouts = restart_manifest.integrator_layouts
    material_layouts = restart_manifest.material_layouts
    if (
        auxiliary_layouts is None
        or integrator_layouts is None
        or material_layouts is None
        or len(auxiliary_layouts) != 3
        or len(integrator_layouts) != 2
        or len(material_layouts) != 1
    ):
        raise ValueError(
            "Cold FE manifest omitted a declared history, clock, RNG, or material layout."
        )
    u_history_name = auxiliary_layouts[0].name
    content_history_name = auxiliary_layouts[1].name
    clock_history_name = auxiliary_layouts[2].name
    previous_name = integrator_layouts[0].name
    rng_name = integrator_layouts[1].name

    def owned_auxiliary_layouts(identities: tuple[Any, ...], /) -> tuple[Any, ...]:
        return (
            phx.solver.FiniteElementRestartStateLayout(
                u_history_name,
                phx.solver.FiniteElementRestartStateRole.HISTORY,
                phx.solver.FiniteElementRestartStateAssociation.OWNED_ROWS,
                ownership=identities[0].ownership(),
            ),
            phx.solver.FiniteElementRestartStateLayout(
                content_history_name,
                phx.solver.FiniteElementRestartStateRole.HISTORY,
                phx.solver.FiniteElementRestartStateAssociation.OWNED_ROWS,
                ownership=identities[1].ownership(),
            ),
            phx.solver.FiniteElementRestartStateLayout.from_stored_fields(
                auxiliary_layouts[2]
            ),
        )

    adaptation_auxiliary_layouts = owned_auxiliary_layouts(adaptation_identities)
    target_auxiliary_layouts = owned_auxiliary_layouts(target_identities)
    transaction = FiniteElementTopologyTransaction(
        lambda mesh, fields, materials, lineage, args: (
            len(fields) == 2
            and np.all(np.isfinite(np.asarray(fields[0])))
            and np.all(np.asarray(fields[0]) > 0.0)
            and np.all(np.isfinite(np.asarray(fields[1])))
        ),
        transaction_id="native-cold-owner-local-fe-topology-adaptation",
    )
    field_entry_ids = (
        ("u", "solver/state/field/u"),
        ("content", "solver/state/field/content"),
    )
    auxiliary_entry_ids = (
        (u_history_name, f"solver/restart/auxiliary/{u_history_name}"),
        (
            content_history_name,
            f"solver/restart/auxiliary/{content_history_name}",
        ),
        (clock_history_name, f"solver/restart/auxiliary/{clock_history_name}"),
    )
    integrator_entry_ids = (
        (previous_name, f"solver/restart/integrator/{previous_name}"),
        (rng_name, f"solver/restart/integrator/{rng_name}"),
    )
    retained_mesh_entry_ids = (
        "mesh/source",
        "mesh/specification",
        "mesh/adaptation-specification",
        "mesh/source-graph-plan",
        "mesh/target-graph-plan",
    )
    return _ReaderTransaction(
        adaptation_auxiliary_layouts=adaptation_auxiliary_layouts,
        adaptation_reprepared_entries=adaptation_reprepared_entries,
        auxiliary_entry_ids=auxiliary_entry_ids,
        clock_history_name=clock_history_name,
        content_history_name=content_history_name,
        field_entry_ids=field_entry_ids,
        integrator_entry_ids=integrator_entry_ids,
        integrator_layouts=integrator_layouts,
        material_layouts=material_layouts,
        migration=migration,
        previous_name=previous_name,
        retained_mesh_entry_ids=retained_mesh_entry_ids,
        rng_name=rng_name,
        target_auxiliary_layouts=target_auxiliary_layouts,
        target_reprepared_entries=target_reprepared_entries,
        transaction=transaction,
        u_history_name=u_history_name,
    )


class _ReaderCone(NamedTuple):
    cone_evidence: dict[str, Any]
    cone_manifest: FiniteElementRestartManifest


def _continue_archived_rank_cone(
    run: _ColdRankRun,
    source: _ReaderSource,
    transaction: _ReaderTransaction,
    loaded: _ReaderArchive,
    geometry: _ReaderGeometry,
) -> _ReaderCone:
    from phydrax.lifecycle import Composition
    from phydrax.meshing._model_codec import read_model_artifact
    from phydrax.solver._finite_element_schedule import FiniteElementRestartManifest

    adaptation_compiled = source.adaptation_compiled
    adaptation_identities = source.adaptation_identities
    adaptation_reprepared_entries = transaction.adaptation_reprepared_entries
    adaptation_specification = loaded.adaptation_specification
    adaptation_view = geometry.adaptation_view
    migration = transaction.migration
    pre_graph_adaptive_result = geometry.pre_graph_adaptive_result
    retained_mesh_entry_ids = transaction.retained_mesh_entry_ids
    source_compiled = source.source_compiled
    source_graph_plan = loaded.source_graph_plan
    source_identities = source.source_identities
    source_layouts = source.source_layouts
    source_manifest = geometry.source_manifest
    source_view = geometry.source_view
    specification = loaded.specification
    target_compiled = source.target_compiled
    target_graph_plan = loaded.target_graph_plan
    target_identities = source.target_identities
    target_reprepared_entries = transaction.target_reprepared_entries
    target_view = geometry.target_view
    cone_archive = run.cone_archive
    group = run.group
    rank = run.rank

    from .cold_fe_cone_reader import continue_cone_restart

    cone_composition = read_model_artifact(
        cone_archive,
        expected_type=Composition,
        restore=_restore_composition,
        limits=None,
    )
    cone_manifest = cone_composition.entry("solver/restart-manifest").value
    if not isinstance(cone_manifest, FiniteElementRestartManifest):
        raise TypeError("Cold cone archive lost its FE restart manifest.")
    cone_live_composition = _source_composition(
        source_view,
        source_manifest,
        cone_manifest,
        source_layouts,
        specification,
        adaptation_specification,
        source_graph_plan,
        target_graph_plan,
    )
    cone_evidence = continue_cone_restart(
        cone_live_composition,
        cone_manifest,
        source_view,
        adaptation_view,
        target_view,
        source_compiled,
        adaptation_compiled,
        target_compiled,
        source_identities,
        adaptation_identities,
        target_identities,
        pre_graph_adaptive_result,
        migration,
        group,
        adaptation_reprepared_entries,
        target_reprepared_entries,
        retained_mesh_entry_ids,
        rank=rank,
    )
    return _ReaderCone(
        cone_evidence=cone_evidence,
        cone_manifest=cone_manifest,
    )


class _ReaderMigration(NamedTuple):
    adapted_state: FiniteElementAcceptedState
    bank_refused: bool
    continued_state: FiniteElementAcceptedState
    moved: Any
    refused_bank: Any
    refused_migration: Any
    result: Any
    source_composition_id: str
    stale_refused: bool
    target_materials: MaterialTransaction


def _commit_rank_migration(
    run: _ColdRankRun,
    transaction: _ReaderTransaction,
    source: _ReaderSource,
    geometry: _ReaderGeometry,
    loaded: _ReaderArchive,
) -> _ReaderMigration:
    import phydrax as phx
    from phydrax.solver._finite_element_adaptivity import (
        FiniteElementOwnerLocalTopologyResult,
        FiniteElementRepartitionResult,
    )

    adaptation_auxiliary_layouts = transaction.adaptation_auxiliary_layouts
    adaptation_compiled = source.adaptation_compiled
    adaptation_discretization = source.adaptation_discretization
    adaptation_identities = source.adaptation_identities
    adaptation_u_identity = source.adaptation_u_identity
    adaptation_view = geometry.adaptation_view
    content_history_name = transaction.content_history_name
    migration = transaction.migration
    restart_manifest = loaded.restart_manifest
    rng_name = transaction.rng_name
    source_composition = source.source_composition
    stored_state = loaded.stored_state
    target_compiled = source.target_compiled
    target_discretization = source.target_discretization
    target_identities = source.target_identities
    target_view = geometry.target_view
    native_transaction = transaction.transaction
    group = run.group
    rank = run.rank
    require_global_flag = run.require_global_flag

    def adapt(
        declared_auxiliary_layouts: tuple[Any, ...], /
    ) -> FiniteElementOwnerLocalTopologyResult:
        return native_transaction.adapt_owner_local(
            restart_manifest,
            source.source_compiled,
            adaptation_compiled,
            source.source_identities,
            adaptation_identities,
            geometry.pre_graph_adaptive_result,
            source_composition,
            group,
            geometry.source_view,
            adaptation_view,
            state_entry_id="solver/state",
            geometry_entry_id="mesh/geometry",
            field_entry_ids=transaction.field_entry_ids,
            material_entry_id="solver/state/materials",
            auxiliary_entry_ids=transaction.auxiliary_entry_ids,
            integrator_entry_ids=transaction.integrator_entry_ids,
            target_auxiliary_layouts=declared_auxiliary_layouts,
            target_integrator_layouts=transaction.integrator_layouts,
            target_material_layouts=transaction.material_layouts,
            retain_entry_ids=transaction.retained_mesh_entry_ids,
            reprepare_entries=transaction.adaptation_reprepared_entries,
            axis_name=f"{_AXIS_NAME}_topology_adaptation",
        )

    def repartition(
        adapted: FiniteElementOwnerLocalTopologyResult,
        candidate_target_view: OwnerLocalCellGeometry,
        /,
    ) -> FiniteElementRepartitionResult:
        candidate_migration = candidate_target_view.graph_migration_evidence
        if adapted.rebind_receipt is None or candidate_migration is None:
            raise RuntimeError(
                "Adapted FE state has no published composition or target migration."
            )
        return native_transaction.repartition(
            adapted.manifest,
            adaptation_compiled,
            target_compiled,
            adapted.target_identity_plans,
            target_identities,
            candidate_migration,
            adapted.rebind_receipt.composition,
            group,
            adaptation_view,
            candidate_target_view,
            state_entry_id="solver/state",
            geometry_entry_id="mesh/geometry",
            field_entry_ids=transaction.field_entry_ids,
            material_entry_id="solver/state/materials",
            auxiliary_entry_ids=transaction.auxiliary_entry_ids,
            integrator_entry_ids=transaction.integrator_entry_ids,
            target_auxiliary_layouts=transaction.target_auxiliary_layouts,
            target_integrator_layouts=transaction.integrator_layouts,
            target_material_layouts=transaction.material_layouts,
            retain_entry_ids=transaction.retained_mesh_entry_ids,
            reprepare_entries=transaction.target_reprepared_entries,
            axis_name=f"{_AXIS_NAME}_adapted_repartition",
        )

    source_composition_id = source_composition.composition_id

    invalid_content_history_layout = phx.solver.FiniteElementRestartStateLayout(
        content_history_name,
        phx.solver.FiniteElementRestartStateRole.HISTORY,
        phx.solver.FiniteElementRestartStateAssociation.OWNED_ROWS,
        ownership=adaptation_u_identity.ownership(),
    )
    rank_layouts = (
        (
            adaptation_auxiliary_layouts[0],
            invalid_content_history_layout,
            adaptation_auxiliary_layouts[2],
        )
        if rank == 1
        else adaptation_auxiliary_layouts
    )
    refused_bank = adapt(rank_layouts)
    bank_refused = (
        _rank_refused_without_partial_commit(
            refused_bank, stored_state, restart_manifest, rng_name
        )
        and bool(refused_bank.diagnostics)
        and source_composition.composition_id == source_composition_id
    )
    require_global_flag(bank_refused, "collective P1/P0 restart-bank refusal")
    result = adapt(adaptation_auxiliary_layouts)
    if (
        not isinstance(result, FiniteElementOwnerLocalTopologyResult)
        or not bool(np.asarray(result.committed))
        or result.rebind_receipt is None
        or not result.rebind_receipt.published
    ):
        diagnostics = "invalid owner-local FE topology result"
        if isinstance(result, FiniteElementOwnerLocalTopologyResult):
            diagnostics = result.diagnostics
        raise RuntimeError(f"Owner-local FE topology adaptation refused: {diagnostics!r}")
    adapted_composition_id = result.rebind_receipt.composition.composition_id
    refused_migration, stale_refused = _verify_stale_rank_migration_refusal(
        run,
        migration,
        target_view,
        result,
        repartition,
        result.rebind_receipt.composition,
        adapted_composition_id,
        rng_name,
    )
    moved = repartition(result, target_view)
    if (
        not isinstance(moved, FiniteElementRepartitionResult)
        or not bool(np.asarray(moved.committed))
        or moved.rebind_receipt is None
        or not moved.rebind_receipt.published
        or tuple(plan.plan_id for plan in moved.target_identity_plans)
        != tuple(plan.plan_id for plan in target_identities)
    ):
        diagnostics = "invalid owner-local FE repartition result"
        if isinstance(moved, FiniteElementRepartitionResult):
            diagnostics = moved.diagnostics
        raise RuntimeError(f"Adapted owner-local FE repartition refused: {diagnostics!r}")
    adapted_state = result.state
    continued_state = moved.state
    target_materials = continued_state.materials
    if (
        continued_state.time <= 0.0
        or continued_state.time != stored_state.time
        or continued_state.step != stored_state.step
        or continued_state.topology_id != target_view.source_topology_id
        or continued_state.prepared_id != target_discretization.prepared_id
        or continued_state.compilation_id != target_compiled.compilation_id
        or moved.manifest.state.accepted_id != continued_state.accepted_id
        or adapted_state.time != stored_state.time
        or adapted_state.topology_id != adaptation_view.source_topology_id
        or adapted_state.prepared_id != adaptation_discretization.prepared_id
        or adapted_state.compilation_id != adaptation_compiled.compilation_id
        or target_materials is None
    ):
        raise RuntimeError(
            "FE commit lost accepted clock, target solver authority, or material state."
        )
    return _ReaderMigration(
        adapted_state=adapted_state,
        bank_refused=bank_refused,
        continued_state=continued_state,
        moved=moved,
        refused_bank=refused_bank,
        refused_migration=refused_migration,
        result=result,
        source_composition_id=source_composition_id,
        stale_refused=stale_refused,
        target_materials=target_materials,
    )


def _verify_stale_rank_migration_refusal(
    run: _ColdRankRun,
    migration: OwnerLocalGraphMigrationEvidence,
    target_view: OwnerLocalCellGeometry,
    result: FiniteElementOwnerLocalTopologyResult,
    repartition: Callable[
        [FiniteElementOwnerLocalTopologyResult, OwnerLocalCellGeometry],
        FiniteElementRepartitionResult,
    ],
    adapted_composition: Composition,
    adapted_composition_id: str,
    rng_name: str,
) -> tuple[FiniteElementRepartitionResult, bool]:
    import equinox as eqx

    from phydrax.meshing._distribution import OwnerLocalGraphMigrationEvidence

    # A migration naming another target directory refuses the repartition on
    # every rank and leaves the adapted state unpublished.
    stale_migration = OwnerLocalGraphMigrationEvidence(
        migration.result,
        migration.source_candidate_id,
        migration.source_part_id,
        migration.periodic_face_coverage_id,
        migration.source_directory_id,
        migration.target_part_id,
        f"{migration.target_directory_id}:stale",
        migration.group_id,
        migration.local_rank,
        migration.part_count,
        migration.target_cell_ids,
    )
    stale_target_view = eqx.tree_at(
        lambda current: current.graph_migration_evidence,
        target_view,
        stale_migration,
    )
    refused_migration = repartition(result, stale_target_view)
    stale_refused = (
        _rank_refused_without_partial_commit(
            refused_migration, result.state, result.manifest, rng_name
        )
        and bool(refused_migration.diagnostics)
        and adapted_composition.composition_id == adapted_composition_id
    )
    run.require_global_flag(stale_refused, "collective stale graph-migration refusal")
    return refused_migration, stale_refused


class _ReaderPlacement(NamedTuple):
    expected_values: np.ndarray
    migrated_values: np.ndarray
    target_content_values: np.ndarray
    target_integral: float
    target_minimum: float
    target_normalized_residual: float
    target_residual: float
    transfer_by_layout: Any


def _verify_migrated_rank_placement(
    run: _ColdRankRun,
    source: _ReaderSource,
    geometry: _ReaderGeometry,
    migration: _ReaderMigration,
) -> _ReaderPlacement:
    from phydrax.solver._finite_element_adaptivity import (
        FiniteElementOwnerLocalFieldTransferEvidence,
    )

    adaptation_identities = source.adaptation_identities
    adaptation_view = geometry.adaptation_view
    continued_state = migration.continued_state
    pre_graph_adaptive_result = geometry.pre_graph_adaptive_result
    result = migration.result
    target_compiled = source.target_compiled
    target_discretization = source.target_discretization
    target_layouts = source.target_layouts
    target_u_identity = source.target_u_identity
    target_view = geometry.target_view
    gather_scalar = run.gather_scalar

    target_physical = _worker_solve_record(
        target_compiled, target_discretization, target_view
    )
    target_integral = float(np.sum(gather_scalar(target_physical["physical_integral"])))
    target_minimum = float(
        np.min(
            gather_scalar(
                np.inf
                if target_physical["minimum_value"] is None
                else target_physical["minimum_value"]
            )
        )
    )
    target_residual = float(np.max(gather_scalar(target_physical["residual_norm"])))
    target_rhs_norm = float(np.max(gather_scalar(target_physical["rhs_norm"])))
    target_normalized_residual = target_residual / max(1.0, target_rhs_norm)
    expected_target_values, _ = target_u_identity.shard_values(target_physical["values"])
    migrated_values = np.asarray(continued_state.fields[0], dtype=np.float64)
    target_content_values = np.asarray(continued_state.fields[1], dtype=np.float64)
    expected_values = np.asarray(expected_target_values, dtype=np.float64)
    if migrated_values.shape != expected_values.shape:
        raise RuntimeError(
            "Committed P1 FE rows differ from the current target identity plan."
        )
    # An owner with no adapted cells has no local vertex stencil by design.
    adapted_owner_is_empty = int(np.asarray(adaptation_view.owned_cell_ids).size) == 0
    expected_stencil_id = (
        None
        if pre_graph_adaptive_result.vertex_stencil is None
        else pre_graph_adaptive_result.vertex_stencil.stencil_id
    )
    if (
        result.adaptive_result_id != pre_graph_adaptive_result.result_id
        or (expected_stencil_id is None) != adapted_owner_is_empty
        or result.vertex_stencil_id != expected_stencil_id
        or tuple(plan.plan_id for plan in result.target_identity_plans)
        != tuple(plan.plan_id for plan in adaptation_identities)
        or len(result.field_transfers) != 2
        or any(
            not isinstance(transfer, FiniteElementOwnerLocalFieldTransferEvidence)
            for transfer in result.field_transfers
        )
    ):
        raise RuntimeError(
            "Atomic FE topology result lost exact P1/P0 transfer identities."
        )
    transfer_by_layout = {
        transfer.field_layout_id: transfer for transfer in result.field_transfers
    }
    if set(transfer_by_layout) != {layout.layout_id for layout in target_layouts}:
        raise RuntimeError(
            "Atomic FE topology result omitted a registered P1 or P0 field transfer."
        )
    return _ReaderPlacement(
        expected_values=expected_values,
        migrated_values=migrated_values,
        target_content_values=target_content_values,
        target_integral=target_integral,
        target_minimum=target_minimum,
        target_normalized_residual=target_normalized_residual,
        target_residual=target_residual,
        transfer_by_layout=transfer_by_layout,
    )


class _ReaderTransfers(NamedTuple):
    content_transfer: Any
    expected_content_values: np.ndarray
    u_transfer: Any


def _verify_rank_field_transfer_identity(
    source: _ReaderSource,
    geometry: _ReaderGeometry,
    migration: _ReaderMigration,
    placement: _ReaderPlacement,
) -> _ReaderTransfers:
    import phydrax as phx
    from phydrax._fingerprint import canonical_fingerprint

    adaptation_content_identity = source.adaptation_content_identity
    adaptation_u_identity = source.adaptation_u_identity
    adaptation_view = geometry.adaptation_view
    adapted_state = migration.adapted_state
    pre_graph_adaptive_result = geometry.pre_graph_adaptive_result
    result = migration.result
    source_composition = source.source_composition
    source_content_identity = source.source_content_identity
    source_identities = source.source_identities
    source_u_identity = source.source_u_identity
    target_layouts = source.target_layouts
    transfer_by_layout = placement.transfer_by_layout

    u_transfer = transfer_by_layout[target_layouts[0].layout_id]
    content_transfer = transfer_by_layout[target_layouts[1].layout_id]
    expected_content_values = np.asarray(content_transfer.target_values, dtype=np.float64)

    # A field transfer binds its source field entry's structure and the
    # group-wide owned-field structure of the adapted target placement, whose
    # owner directory is the adaptation view's graph-migration target.
    adaptation_migration = adaptation_view.graph_migration_evidence
    if adaptation_migration is None:
        raise RuntimeError("Adapted FE view lost its graph-migration authority.")

    def target_field_structure(layout_id: str, identity: Any, /) -> str:
        return canonical_fingerprint(
            {
                "kind": "owner-local-finite-element-owned-field",
                "layout": layout_id,
                "identity": identity.ownership().identity_id,
                "target_topology": adaptation_view.source_topology_id,
                "target_geometry": adaptation_view.source_geometry_id,
                "target_directory": adaptation_migration.target_directory_id,
            }
        )

    u_source_structure = source_composition.entry("solver/state/field/u").structure_id
    content_source_structure = source_composition.entry(
        "solver/state/field/content"
    ).structure_id
    u_target_structure = target_field_structure(
        u_transfer.field_layout_id, adaptation_u_identity
    )
    content_target_structure = target_field_structure(
        content_transfer.field_layout_id, adaptation_content_identity
    )
    if tuple(plan.plan_id for plan in source_identities) != tuple(
        transfer.source_plan_id for transfer in result.field_transfers
    ) and set(transfer.source_plan_id for transfer in result.field_transfers) != {
        plan.plan_id for plan in source_identities
    }:
        raise RuntimeError(
            "Atomic FE field transfers do not bind both source identity plans."
        )
    u_failures = tuple(
        name
        for name, failed in (
            ("conservative", u_transfer.conservative),
            (
                "semantics",
                u_transfer.semantics
                is not phx.solver.FiniteElementFieldTransferSemantics.NONCONSERVATIVE_INTERPOLATION,
            ),
            (
                "adaptive-result",
                u_transfer.adaptive_result_id != pre_graph_adaptive_result.result_id,
            ),
            ("vertex-stencil", u_transfer.vertex_stencil_id != result.vertex_stencil_id),
            ("source-plan", u_transfer.source_plan_id != source_u_identity.plan_id),
            ("target-plan", u_transfer.target_plan_id != adaptation_u_identity.plan_id),
            ("source-structure", u_transfer.source_structure_id != u_source_structure),
            ("target-structure", u_transfer.target_structure_id != u_target_structure),
        )
        if failed
    )
    if u_failures:
        raise RuntimeError(
            "P1 owner-local transfer lost its interpolation/stencil identity: "
            f"{', '.join(u_failures)}."
        )
    content_failures = tuple(
        name
        for name, failed in (
            ("conservative", not content_transfer.conservative),
            (
                "semantics",
                content_transfer.semantics
                is not phx.solver.FiniteElementFieldTransferSemantics.CONSERVATIVE_CELL_AVERAGE,
            ),
            (
                "adaptive-result",
                content_transfer.adaptive_result_id
                != pre_graph_adaptive_result.result_id,
            ),
            (
                "source-plan",
                content_transfer.source_plan_id != source_content_identity.plan_id,
            ),
            (
                "target-plan",
                content_transfer.target_plan_id != adaptation_content_identity.plan_id,
            ),
            (
                "source-structure",
                content_transfer.source_structure_id != content_source_structure,
            ),
            (
                "target-structure",
                content_transfer.target_structure_id != content_target_structure,
            ),
            ("conservation-evidence", not content_transfer.conservation_evidence_id),
            (
                "integrals",
                content_transfer.source_integral is None
                or content_transfer.target_integral is None
                or content_transfer.conservation_defect is None
                or content_transfer.conservation_bound is None,
            ),
            (
                "target-rows",
                expected_content_values.shape != np.shape(adapted_state.fields[1]),
            ),
        )
        if failed
    )
    if content_failures:
        raise RuntimeError(
            "Conservative P0 content transfer omitted its exact identity or integral "
            f"evidence: {', '.join(content_failures)}."
        )
    return _ReaderTransfers(
        content_transfer=content_transfer,
        expected_content_values=expected_content_values,
        u_transfer=u_transfer,
    )


class _ReaderBalance(NamedTuple):
    content_transfer_bound: float
    content_transfer_defect: float
    content_transfer_source_integral: float
    content_transfer_target_integral: float
    target_content_absolute_integral: float
    target_content_integral: float
    target_content_maximum: float
    target_content_maximum_by_rank: np.ndarray
    target_content_minimum: float
    target_content_minimum_by_rank: np.ndarray
    target_content_rounding_bound: float
    target_content_transfer_error: float
    transfer_error: float


def _verify_rebound_rank_balance(
    run: _ColdRankRun,
    migration: _ReaderMigration,
    identities: _ReaderTransfers,
    placement: _ReaderPlacement,
    source: _ReaderSource,
    geometry: _ReaderGeometry,
) -> _ReaderBalance:
    adapted_state = migration.adapted_state
    content_transfer = identities.content_transfer
    expected_content_values = identities.expected_content_values
    expected_values = placement.expected_values
    migrated_values = placement.migrated_values
    source_cell_count = source.source_cell_count
    source_content_absolute_integral = source.source_content_absolute_integral
    source_content_integral = source.source_content_integral
    source_content_rounding_bound = source.source_content_rounding_bound
    target_content_identity = source.target_content_identity
    target_content_values = placement.target_content_values
    target_discretization = source.target_discretization
    target_placement = source.target_placement
    target_view = geometry.target_view
    u_transfer = identities.u_transfer
    gather_scalar = run.gather_scalar

    u_transfer_values = np.asarray(u_transfer.target_values, dtype=np.float64)
    adapted_values = np.asarray(adapted_state.fields[0], dtype=np.float64)
    if u_transfer_values.shape != adapted_values.shape:
        raise RuntimeError(
            "P1 field-transfer evidence rows differ from the committed adapted field."
        )
    # The adaptation commits exactly its transfer evidence; the repartition then
    # moves those rows, and the moved P1 field matches a fresh target solve.
    target_content_transfer_error = float(
        np.max(
            np.abs(
                np.asarray(adapted_state.fields[1], dtype=np.float64)
                - expected_content_values
            ),
            initial=0.0,
        )
    )
    target_u_transfer_error = float(
        np.max(np.abs(adapted_values - u_transfer_values), initial=0.0)
    )
    transfer_error = max(
        float(np.max(np.abs(migrated_values - expected_values), initial=0.0)),
        target_content_transfer_error,
        target_u_transfer_error,
    )
    target_content_integral = float(
        np.sum(
            gather_scalar(
                _periodic_p0_owner_integral(
                    target_view,
                    target_discretization,
                    target_content_identity,
                    target_content_values,
                )
            )
        )
    )
    target_content_absolute_integral = float(
        np.sum(
            gather_scalar(
                _periodic_p0_owner_integral(
                    target_view,
                    target_discretization,
                    target_content_identity,
                    np.abs(target_content_values),
                )
            )
        )
    )
    target_content_minimum_by_rank = gather_scalar(
        float(np.min(target_content_values, initial=np.inf))
    )
    target_content_maximum_by_rank = gather_scalar(
        float(np.max(target_content_values, initial=-np.inf))
    )
    target_content_minimum = float(np.min(target_content_minimum_by_rank, initial=np.inf))
    target_content_maximum = float(
        np.max(target_content_maximum_by_rank, initial=-np.inf)
    )
    target_content_rounding_bound = (
        16.0
        * np.finfo(np.float64).eps
        * max(
            1.0,
            source_content_absolute_integral + target_content_absolute_integral,
        )
        * max(
            1,
            source_cell_count + int(np.sum(target_placement[:, 0])) + 8,
        )
    )
    content_transfer_source_integral = float(np.asarray(content_transfer.source_integral))
    content_transfer_target_integral = float(np.asarray(content_transfer.target_integral))
    content_transfer_defect = float(np.asarray(content_transfer.conservation_defect))
    content_transfer_bound = float(content_transfer.conservation_bound)
    if (
        abs(source_content_integral - content_transfer_source_integral)
        > source_content_rounding_bound
        or abs(target_content_integral - content_transfer_target_integral)
        > target_content_rounding_bound
        or abs(
            content_transfer_defect
            - (content_transfer_target_integral - content_transfer_source_integral)
        )
        > target_content_rounding_bound
        or abs(content_transfer_defect) > content_transfer_bound
        or abs(target_content_integral - source_content_integral)
        > target_content_rounding_bound
        or abs(target_content_integral) > target_content_rounding_bound
        or not np.isfinite(target_content_minimum)
        or not np.isfinite(target_content_maximum)
        or target_content_maximum - target_content_minimum <= 1.0e-8
    ):
        raise RuntimeError(
            "Conservative periodic P0 content failed its owner-reduced integral or variation oracle."
        )
    return _ReaderBalance(
        content_transfer_bound=content_transfer_bound,
        content_transfer_defect=content_transfer_defect,
        content_transfer_source_integral=content_transfer_source_integral,
        content_transfer_target_integral=content_transfer_target_integral,
        target_content_absolute_integral=target_content_absolute_integral,
        target_content_integral=target_content_integral,
        target_content_maximum=target_content_maximum,
        target_content_maximum_by_rank=target_content_maximum_by_rank,
        target_content_minimum=target_content_minimum,
        target_content_minimum_by_rank=target_content_minimum_by_rank,
        target_content_rounding_bound=target_content_rounding_bound,
        target_content_transfer_error=target_content_transfer_error,
        transfer_error=transfer_error,
    )


class _ReaderHistory(NamedTuple):
    material_site: Any
    source_integrators: Any
    source_material: Any


def _verify_rebound_rank_history(
    run: _ColdRankRun,
    transaction: _ReaderTransaction,
    migration: _ReaderMigration,
    source: _ReaderSource,
    placement: _ReaderPlacement,
    loaded: _ReaderArchive,
    geometry: _ReaderGeometry,
    balance: _ReaderBalance,
) -> _ReaderHistory:
    import jax

    import phydrax as phx

    clock_history_name = transaction.clock_history_name
    content_history_name = transaction.content_history_name
    continued_state = migration.continued_state
    domain_measure = source.domain_measure
    migrated_values = placement.migrated_values
    moved = migration.moved
    previous_name = transaction.previous_name
    restart_manifest = loaded.restart_manifest
    rng_name = transaction.rng_name
    source_composition = source.source_composition
    source_composition_id = migration.source_composition_id
    source_integral = source.source_integral
    stored_state = loaded.stored_state
    target_integral = placement.target_integral
    target_manifest = geometry.target_manifest
    target_minimum = placement.target_minimum
    target_normalized_residual = placement.target_normalized_residual
    target_residual = placement.target_residual
    transfer_error = balance.transfer_error
    u_history_name = transaction.u_history_name
    archive = run.archive

    committed_banks = dict(moved.manifest.auxiliary_state)
    source_banks = dict(restart_manifest.auxiliary_state)
    if (
        not np.array_equal(
            np.asarray(committed_banks[u_history_name]),
            migrated_values,
        )
        or not np.array_equal(
            np.asarray(committed_banks[content_history_name]),
            np.asarray(continued_state.fields[1]),
        )
        or not np.array_equal(
            np.asarray(committed_banks[clock_history_name]),
            np.asarray(source_banks[clock_history_name]),
        )
    ):
        raise RuntimeError(
            "Owner-local FE P1/P0 history or clock banks changed during commit."
        )
    committed_integrators = dict(moved.manifest.integrator_state)
    source_integrators = dict(restart_manifest.integrator_state)
    if (
        not np.array_equal(
            np.asarray(committed_integrators[previous_name]),
            np.asarray(source_integrators[previous_name]),
        )
        or not jax.dtypes.issubdtype(
            committed_integrators[rng_name].dtype, jax.dtypes.prng_key
        )
        or not np.array_equal(
            jax.random.key_data(committed_integrators[rng_name]),
            jax.random.key_data(source_integrators[rng_name]),
        )
    ):
        raise RuntimeError(
            "Owner-local FE integrator or typed RNG banks changed during commit."
        )
    source_materials = stored_state.materials
    target_materials = migration.target_materials
    if source_materials is None:
        raise RuntimeError("Cold FE source state lost its material transaction.")
    material_site = phx.equations.MaterialSiteId("steel:integration-site:0")
    source_material = source_materials.state(material_site)
    target_material = target_materials.state(material_site)
    if (
        source_material.model_id != target_material.model_id
        or source_material.state_version != target_material.state_version
        or not np.array_equal(
            np.asarray(source_material.committed),
            np.asarray(target_material.committed),
        )
        or not np.array_equal(
            np.asarray(source_material.trial),
            np.asarray(target_material.trial),
        )
    ):
        raise RuntimeError(
            "Replicated FE material state changed during owner-local commit."
        )
    receipt_composition = moved.rebind_receipt.composition
    if (
        receipt_composition.entry("mesh/geometry").revision_id
        != target_manifest.manifest_id
        or receipt_composition.entry("mesh/geometry").structure_id
        != target_manifest.source_geometry_id
        or receipt_composition.entry("solver/state").revision_id
        != continued_state.accepted_id
    ):
        raise RuntimeError(
            "Published FE state is not bound to the current compact target manifest."
        )
    if (
        transfer_error > 2.0e-9
        or abs(target_integral - source_integral) > 2.0e-9 * max(1.0, abs(domain_measure))
        or abs(target_integral - domain_measure) > 2.0e-9 * max(1.0, abs(domain_measure))
        or target_minimum <= 0.0
        or not np.isfinite(target_residual)
        or target_normalized_residual > 2.0e-9
        or source_composition.composition_id != source_composition_id
        or archive.stat().st_size <= 0
    ):
        raise RuntimeError(
            "Owner-local FE next solve failed conservation, positivity, or rebind oracles."
        )
    return _ReaderHistory(
        material_site=material_site,
        source_integrators=source_integrators,
        source_material=source_material,
    )


class _ReaderStepProgram(NamedTuple):
    next_step_evidence: Any
    solve_next_step: Any
    target_content_reference_values: np.ndarray


def _rank_next_step_program(
    run: _ColdRankRun,
    source: _ReaderSource,
    balance: _ReaderBalance,
    geometry: _ReaderGeometry,
) -> _ReaderStepProgram:
    from phydrax.solver._finite_element_schedule import FiniteElementAttemptResult

    domain_measure = source.domain_measure
    target_compiled = source.target_compiled
    target_content_absolute_integral = balance.target_content_absolute_integral
    target_content_identity = source.target_content_identity
    target_content_integral = balance.target_content_integral
    target_discretization = source.target_discretization
    target_placement = source.target_placement
    target_u_identity = source.target_u_identity
    target_view = geometry.target_view
    gather_scalar = run.gather_scalar

    next_step_evidence: dict[str, float] = {}

    target_content_reference_full = _periodic_p0_content_values(
        target_view, target_discretization
    )
    target_content_reference_values, _ = target_content_identity.shard_values(
        target_content_reference_full
    )

    def solve_next_step(
        accepted: FiniteElementAcceptedState,
        start_time: Any,
        end_time: Any,
        time_law: Any,
        args: Any,
    ) -> FiniteElementAttemptResult:
        local_ok = len(accepted.fields) == 2
        candidate_values = accepted.fields[0]
        candidate_content_values = accepted.fields[1] if local_ok else candidate_values
        physical_next: dict[str, Any] | None = None
        content_reanalysis_error = float("inf")
        try:
            law_value = float(np.asarray(time_law.value(end_time, args)))
            physical_next = _worker_solve_record(
                target_compiled, target_discretization, target_view
            )
            candidate_values, _ = target_u_identity.shard_values(physical_next["values"])
            candidate_content_values, _ = target_content_identity.shard_values(
                physical_next["content_values"]
            )
            content_reanalysis_error = float(
                np.max(
                    np.abs(
                        np.asarray(candidate_content_values, dtype=np.float64)
                        - np.asarray(target_content_reference_values, dtype=np.float64)
                    ),
                    initial=0.0,
                )
            )
            local_ok = (
                local_ok
                and np.isfinite(law_value)
                and law_value == 1.0
                and np.shape(candidate_values) == np.shape(accepted.fields[0])
                and np.shape(candidate_content_values) == np.shape(accepted.fields[1])
                and np.all(np.isfinite(np.asarray(candidate_content_values)))
                and content_reanalysis_error <= 2.0e-10
            )
        except Exception:
            local_ok = False
        all_local_solves_ok = bool(
            np.all(gather_scalar(int(local_ok), dtype=np.int32) == 1)
        )
        if not all_local_solves_ok or physical_next is None:
            return FiniteElementAttemptResult(
                accepted.fields,
                False,
                materials=accepted.materials,
                retry_requested=False,
                diagnostics={"accepted_physical_solve": False},
            )
        step_integral = float(np.sum(gather_scalar(physical_next["physical_integral"])))
        step_minimum = float(
            np.min(
                gather_scalar(
                    np.inf
                    if physical_next["minimum_value"] is None
                    else physical_next["minimum_value"]
                )
            )
        )
        step_residual = float(np.max(gather_scalar(physical_next["residual_norm"])))
        step_rhs_norm = float(np.max(gather_scalar(physical_next["rhs_norm"])))
        normalized_residual = step_residual / max(1.0, step_rhs_norm)
        step_content_integral_local = _periodic_p0_owner_integral(
            target_view,
            target_discretization,
            target_content_identity,
            candidate_content_values,
        )
        step_content_integral = float(np.sum(gather_scalar(step_content_integral_local)))
        step_content_absolute_integral = float(
            np.sum(
                gather_scalar(
                    _periodic_p0_owner_integral(
                        target_view,
                        target_discretization,
                        target_content_identity,
                        np.abs(np.asarray(candidate_content_values, dtype=np.float64)),
                    )
                )
            )
        )
        step_content_minimum = float(
            np.min(
                gather_scalar(
                    float(
                        np.min(
                            np.asarray(candidate_content_values, dtype=np.float64),
                            initial=np.inf,
                        )
                    )
                )
            )
        )
        step_content_maximum = float(
            np.max(
                gather_scalar(
                    float(
                        np.max(
                            np.asarray(candidate_content_values, dtype=np.float64),
                            initial=-np.inf,
                        )
                    )
                )
            )
        )
        step_content_rounding_bound = (
            16.0
            * np.finfo(np.float64).eps
            * max(1.0, target_content_absolute_integral + step_content_absolute_integral)
            * max(1, int(np.sum(target_placement[:, 0])) + 8)
        )
        step_accepted = (
            abs(step_integral - domain_measure) <= 2.0e-9 * max(1.0, abs(domain_measure))
            and step_minimum > 0.0
            and normalized_residual <= 2.0e-9
            and abs(step_content_integral - target_content_integral)
            <= step_content_rounding_bound
            and np.isfinite(step_content_minimum)
            and np.isfinite(step_content_maximum)
            and step_content_maximum - step_content_minimum > 1.0e-8
        )
        if not step_accepted:
            return FiniteElementAttemptResult(
                accepted.fields,
                False,
                materials=accepted.materials,
                retry_requested=False,
                diagnostics={"accepted_physical_solve": False},
            )
        next_step_evidence.update(
            {
                "integral": step_integral,
                "minimum": step_minimum,
                "residual": step_residual,
                "normalized_residual": normalized_residual,
                "content_integral": step_content_integral,
                "content_absolute_integral": step_content_absolute_integral,
                "content_minimum": step_content_minimum,
                "content_maximum": step_content_maximum,
                "content_reanalysis_error": content_reanalysis_error,
                "content_rounding_bound": step_content_rounding_bound,
            }
        )
        return FiniteElementAttemptResult(
            (candidate_values, candidate_content_values),
            True,
            materials=accepted.materials,
            diagnostics={"accepted_physical_solve": True},
        )

    return _ReaderStepProgram(
        next_step_evidence=next_step_evidence,
        solve_next_step=solve_next_step,
        target_content_reference_values=target_content_reference_values,
    )


class _ReaderAdvance(NamedTuple):
    next_diagnostics: Any
    next_restart_manifest: FiniteElementRestartManifest
    next_state: FiniteElementAcceptedState


def _advance_rebound_rank(
    run: _ColdRankRun,
    transaction: _ReaderTransaction,
    migration: _ReaderMigration,
    source: _ReaderSource,
    history: _ReaderHistory,
    solver: _ReaderStepProgram,
    balance: _ReaderBalance,
    placement: _ReaderPlacement,
) -> _ReaderAdvance:
    import jax

    import phydrax as phx
    from phydrax.solver._finite_element_schedule import (
        FiniteElementAcceptedStepSchedule,
        FiniteElementRestartManifest,
    )

    clock_history_name = transaction.clock_history_name
    content_history_name = transaction.content_history_name
    continued_state = migration.continued_state
    domain_measure = source.domain_measure
    integrator_layouts = transaction.integrator_layouts
    material_layouts = transaction.material_layouts
    material_site = history.material_site
    next_step_evidence = solver.next_step_evidence
    previous_name = transaction.previous_name
    rng_name = transaction.rng_name
    solve_next_step = solver.solve_next_step
    source_integrators = history.source_integrators
    source_material = history.source_material
    target_auxiliary_layouts = transaction.target_auxiliary_layouts
    target_content_integral = balance.target_content_integral
    target_content_reference_values = solver.target_content_reference_values
    target_integral = placement.target_integral
    u_history_name = transaction.u_history_name
    profile = run.profile
    require_global_flag = run.require_global_flag

    step_size = float(
        np.asarray(source_integrators[previous_name], dtype=np.float64).reshape(-1)[0]
    )
    next_time = float(np.asarray(continued_state.time)) + step_size
    schedule = FiniteElementAcceptedStepSchedule(
        solve_next_step,
        schedule_id=f"{profile}-owner-local-fe-next-solve",
    )
    next_state, next_diagnostics = schedule.advance(
        continued_state,
        np.asarray(next_time, dtype=np.float64),
        phx.solver.TimeLaw.constant(1.0, law_id=f"{profile}-steady-unit-source"),
    )
    next_step_accepted = bool(np.asarray(next_diagnostics.accepted))
    require_global_flag(next_step_accepted, "accepted next FE solve step")
    if (
        next_state.time <= continued_state.time
        or next_state.step != continued_state.step + 1
        or next_state.state_version != continued_state.state_version + 1
        or next_state.accepted_id == continued_state.accepted_id
        or next_state.materials is None
    ):
        raise RuntimeError(
            "Accepted FE next solve did not advance time, step, and state identity."
        )
    next_material = next_state.materials.state(material_site)
    if (
        next_material.model_id != source_material.model_id
        or not np.array_equal(
            np.asarray(next_material.committed),
            np.asarray(source_material.committed),
        )
        or not np.array_equal(
            np.asarray(next_material.trial),
            np.asarray(source_material.trial),
        )
    ):
        raise RuntimeError(
            "The stationary FE next step changed its registered material values."
        )
    next_restart_manifest = FiniteElementRestartManifest(
        next_state,
        auxiliary_state=(
            (u_history_name, next_state.fields[0]),
            (content_history_name, next_state.fields[1]),
            (
                clock_history_name,
                np.asarray(
                    (
                        float(np.asarray(continued_state.time)),
                        float(np.asarray(next_state.time)),
                    ),
                    dtype=np.float64,
                ),
            ),
        ),
        integrator_state=(
            (previous_name, np.asarray((step_size,), dtype=np.float64)),
            (rng_name, source_integrators[rng_name]),
        ),
        auxiliary_layouts=target_auxiliary_layouts,
        integrator_layouts=integrator_layouts,
        material_layouts=material_layouts,
    )
    next_auxiliary = dict(next_restart_manifest.auxiliary_state)
    next_integrators = dict(next_restart_manifest.integrator_state)
    if (
        next_restart_manifest.state.accepted_id != next_state.accepted_id
        or not np.array_equal(
            np.asarray(next_auxiliary[u_history_name]),
            np.asarray(next_state.fields[0]),
        )
        or not np.array_equal(
            np.asarray(next_auxiliary[content_history_name]),
            np.asarray(next_state.fields[1]),
        )
        or not np.array_equal(
            np.asarray(next_auxiliary[clock_history_name]),
            np.asarray(
                (
                    float(np.asarray(continued_state.time)),
                    float(np.asarray(next_state.time)),
                ),
                dtype=np.float64,
            ),
        )
        or not np.array_equal(
            np.asarray(next_integrators[previous_name]),
            np.asarray((step_size,), dtype=np.float64),
        )
        or not jax.dtypes.issubdtype(
            next_integrators[rng_name].dtype, jax.dtypes.prng_key
        )
        or not np.array_equal(
            jax.random.key_data(next_integrators[rng_name]),
            jax.random.key_data(source_integrators[rng_name]),
        )
    ):
        raise RuntimeError("Accepted FE next solve lost its typed restart-bank state.")
    # The stationary next solve re-analyses P0 content on the target cells. The
    # committed conservative transfer matches it in integral, not row by row
    # (cell averages of a nonconstant field change under refinement), so the
    # accepted rows are compared to the independent target cell averages.
    next_content_reanalysis_error = float(
        np.max(
            np.abs(
                np.asarray(next_state.fields[1], dtype=np.float64)
                - np.asarray(target_content_reference_values, dtype=np.float64)
            ),
            initial=0.0,
        )
    )
    if (
        abs(next_step_evidence["integral"] - target_integral)
        > 2.0e-9 * max(1.0, abs(domain_measure))
        or next_step_evidence["minimum"] <= 0.0
        or next_step_evidence["normalized_residual"] > 2.0e-9
        or abs(next_step_evidence["content_integral"] - target_content_integral)
        > next_step_evidence["content_rounding_bound"]
        or not np.isfinite(next_step_evidence["content_minimum"])
        or not np.isfinite(next_step_evidence["content_maximum"])
        or next_step_evidence["content_maximum"] - next_step_evidence["content_minimum"]
        <= 1.0e-8
        or np.shape(next_state.fields[1]) != np.shape(continued_state.fields[1])
        or next_content_reanalysis_error > 2.0e-10
    ):
        raise RuntimeError(
            "Accepted FE next solve changed positive P1 or nonconstant P0 state."
        )
    return _ReaderAdvance(
        next_diagnostics=next_diagnostics,
        next_restart_manifest=next_restart_manifest,
        next_state=next_state,
    )


def _reader_rank_record(
    run: _ColdRankRun,
    loaded: _ReaderArchive,
    geometry: _ReaderGeometry,
    migration: _ReaderMigration,
    cone: _ReaderCone,
    identities: _ReaderTransfers,
    balance: _ReaderBalance,
    source: _ReaderSource,
    live_family_archive: dict[str, Any],
    transaction: _ReaderTransaction,
    advance: _ReaderAdvance,
    solver: _ReaderStepProgram,
) -> dict[str, Any]:
    phase = "read"

    return {
        "phase": phase,
        "cone_continuation": cone.cone_evidence,
        "cone_restored_manifest_id": cone.cone_manifest.manifest_id,
        "live_family_archive": live_family_archive,
        "profile_key": run.profile,
        "rank": run.rank,
        "pid": os.getpid(),
        "source_id": geometry.source_view.source_value.source_id,
        "source_revision": geometry.source_view.source_value.source_revision,
        "source_view_id": geometry.source_view.local_view_id,
        "target_view_id": geometry.target_view.local_view_id,
        "source_manifest_id": geometry.source_manifest.manifest_id,
        "target_manifest_id": geometry.target_manifest.manifest_id,
        "source_topology_id": geometry.source_manifest.source_topology_id,
        "target_topology_id": geometry.target_manifest.source_topology_id,
        "source_geometry_id": geometry.source_manifest.source_geometry_id,
        "target_geometry_id": geometry.target_manifest.source_geometry_id,
        "source_distribution_id": geometry.source_view.distribution_id,
        "specification_id": loaded.specification.specification_id,
        "source_graph_plan_id": loaded.source_graph_plan.plan_id,
        "target_graph_plan_id": loaded.target_graph_plan.plan_id,
        "finite_element_graph_evidence_id": geometry.finite_element_graph_evidence.evidence_id,
        "finite_element_graph_result_id": geometry.finite_element_graph_evidence.result.result_id,
        "finite_element_graph_plan_id": geometry.finite_element_graph_evidence.result.plan_id,
        "finite_element_graph_owner_directory_id": (
            geometry.finite_element_graph_evidence.owner_directory_id
        ),
        "target_distribution_id": geometry.target_view.distribution_id,
        "adaptation_specification_id": loaded.adaptation_specification.specification_id,
        "adaptation_view_id": geometry.adaptation_view.local_view_id,
        "adaptation_distribution_id": geometry.adaptation_view.distribution_id,
        "adapted_topology_id": geometry.adaptive_result.target_topology_id,
        "adapted_geometry_id": geometry.adaptive_result.target_geometry_id,
        "adaptive_result_id": geometry.adaptive_result.result_id,
        "pre_graph_adaptive_result_id": geometry.pre_graph_adaptive_result.result_id,
        "adaptive_lineage_id": (
            None
            if geometry.adaptive_result.lineage is None
            else geometry.adaptive_result.lineage.lineage_id
        ),
        "pre_graph_lineage_id": (
            None
            if geometry.pre_graph_adaptive_result.lineage is None
            else geometry.pre_graph_adaptive_result.lineage.lineage_id
        ),
        "adaptive_vertex_transfer_id": (
            None
            if geometry.adaptive_result.vertex_transfer is None
            else geometry.adaptive_result.vertex_transfer.transfer_id
        ),
        "pre_graph_vertex_transfer_id": (
            None
            if geometry.pre_graph_adaptive_result.vertex_transfer is None
            else geometry.pre_graph_adaptive_result.vertex_transfer.transfer_id
        ),
        "source_field_layout_ids": [layout.layout_id for layout in source.source_layouts],
        "target_field_layout_ids": [layout.layout_id for layout in source.target_layouts],
        "source_identity_plan_ids": [plan.plan_id for plan in source.source_identities],
        "target_identity_plan_ids": [plan.plan_id for plan in source.target_identities],
        "finite_element_topology_adaptive_result_id": migration.result.adaptive_result_id,
        "finite_element_topology_vertex_stencil_id": migration.result.vertex_stencil_id,
        "graph_migration_evidence_id": transaction.migration.evidence_id,
        "graph_partition_result_id": transaction.migration.result.result_id,
        "graph_migration_plan_id": transaction.migration.result.plan_id,
        "graph_migration_source_directory_id": transaction.migration.source_directory_id,
        "graph_migration_target_directory_id": transaction.migration.target_directory_id,
        "p1_field_transfer_id": identities.u_transfer.transfer_id,
        "p1_field_transfer_stencil_id": identities.u_transfer.vertex_stencil_id,
        "p0_field_transfer_id": identities.content_transfer.transfer_id,
        "p0_conservation_evidence_id": identities.content_transfer.conservation_evidence_id,
        "restored_state_id": loaded.stored_state.accepted_id,
        "restored_restart_manifest_id": loaded.restart_manifest.manifest_id,
        "next_restart_manifest_id": advance.next_restart_manifest.manifest_id,
        "continued_state_id": migration.continued_state.accepted_id,
        "next_solve_state_id": advance.next_state.accepted_id,
        "restored_time": float(np.asarray(loaded.stored_state.time)),
        "restored_step": int(loaded.stored_state.step),
        "topology_adaptation_time": float(np.asarray(migration.continued_state.time)),
        "topology_adaptation_step": int(migration.continued_state.step),
        "accepted_time": float(np.asarray(advance.next_state.time)),
        "accepted_step": int(advance.next_state.step),
        "source_owned_cell_counts": source.source_placement[:, 0].tolist(),
        "target_owned_cell_counts": source.target_placement[:, 0].tolist(),
        "source_integral": source.source_integral,
        "continued_integral": solver.next_step_evidence["integral"],
        "domain_measure": source.domain_measure,
        "source_content_integral": source.source_content_integral,
        "source_content_absolute_integral": source.source_content_absolute_integral,
        "source_content_rounding_bound": source.source_content_rounding_bound,
        "source_content_minimum": source.source_content_minimum,
        "source_content_maximum": source.source_content_maximum,
        "source_content_minimum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in source.source_content_minimum_by_rank
        ],
        "source_content_maximum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in source.source_content_maximum_by_rank
        ],
        "target_content_integral": balance.target_content_integral,
        "target_content_absolute_integral": balance.target_content_absolute_integral,
        "target_content_rounding_bound": balance.target_content_rounding_bound,
        "target_content_minimum": balance.target_content_minimum,
        "target_content_maximum": balance.target_content_maximum,
        "target_content_minimum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in balance.target_content_minimum_by_rank
        ],
        "target_content_maximum_by_rank": [
            float(value) if np.isfinite(value) else None
            for value in balance.target_content_maximum_by_rank
        ],
        "p0_transfer_source_integral": balance.content_transfer_source_integral,
        "p0_transfer_target_integral": balance.content_transfer_target_integral,
        "p0_transfer_conservation_defect": balance.content_transfer_defect,
        "p0_transfer_conservation_bound": balance.content_transfer_bound,
        "p0_transfer_conservative": identities.content_transfer.conservative,
        "p0_transfer_max_error": balance.target_content_transfer_error,
        "next_content_integral": solver.next_step_evidence["content_integral"],
        "next_content_minimum": solver.next_step_evidence["content_minimum"],
        "next_content_maximum": solver.next_step_evidence["content_maximum"],
        "next_content_rounding_bound": solver.next_step_evidence[
            "content_rounding_bound"
        ],
        "field_minimum": solver.next_step_evidence["minimum"],
        "fe_residual_norm": solver.next_step_evidence["residual"],
        "fe_normalized_residual": solver.next_step_evidence["normalized_residual"],
        "source_restore_max_error": source.source_restore_error,
        "state_transfer_max_error": balance.transfer_error,
        "periodic_adaptation_transfer": geometry.reader_adaptation,
        "periodic_pre_graph_adaptation_transfer": geometry.reader_pre_graph_adaptation,
        "stale_migration_collectively_refused": migration.stale_refused,
        "stale_migration_refusal_diagnostics": migration.refused_migration.diagnostics,
        "invalid_bank_refusal_diagnostics": migration.refused_bank.diagnostics,
        "invalid_bank_collectively_refused": migration.bank_refused,
        "source_reused_after_refusal": source.source_composition.composition_id
        == migration.source_composition_id,
        "history_rebound": True,
        "clock_history_rebound": True,
        "integrator_rebound": True,
        "rng_rebound": True,
        "material_rebound": True,
        "rebind_published": True,
        "next_fe_solve_accepted": bool(np.asarray(advance.next_diagnostics.accepted)),
    }


def _rank_refused_without_partial_commit(
    refusal: FiniteElementOwnerLocalTopologyResult | FiniteElementRepartitionResult,
    expected_state: FiniteElementAcceptedState,
    expected_manifest: FiniteElementRestartManifest,
    rng_name: str,
    /,
) -> bool:
    import jax

    import phydrax as phx
    from phydrax.solver._finite_element_adaptivity import (
        FiniteElementOwnerLocalTopologyResult,
        FiniteElementRepartitionResult,
    )

    def same_bytes(left: Any, right: Any, /) -> bool:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        return (
            left_array.dtype == right_array.dtype
            and left_array.shape == right_array.shape
            and left_array.tobytes() == right_array.tobytes()
        )

    def layout_ids(layouts: Any, /) -> tuple[str, ...] | None:
        return None if layouts is None else tuple(layout.layout_id for layout in layouts)

    if (
        not isinstance(
            refusal,
            (FiniteElementOwnerLocalTopologyResult, FiniteElementRepartitionResult),
        )
        or bool(np.asarray(refusal.committed))
        or refusal.state.accepted_id != expected_state.accepted_id
        or refusal.manifest.manifest_id != expected_manifest.manifest_id
        or (refusal.rebind_receipt is not None and refusal.rebind_receipt.published)
        or refusal.state.time != expected_state.time
        or refusal.state.step != expected_state.step
        or refusal.state.state_version != expected_state.state_version
        or refusal.state.schedule_cursor != expected_state.schedule_cursor
        or refusal.state.topology_id != expected_state.topology_id
        or refusal.state.prepared_id != expected_state.prepared_id
        or refusal.state.compilation_id != expected_state.compilation_id
        or layout_ids(refusal.state.field_layouts)
        != layout_ids(expected_state.field_layouts)
        or len(refusal.state.fields) != 2
        or any(
            not same_bytes(actual, expected)
            for actual, expected in zip(
                refusal.state.fields, expected_state.fields, strict=True
            )
        )
        or layout_ids(refusal.manifest.auxiliary_layouts)
        != layout_ids(expected_manifest.auxiliary_layouts)
        or layout_ids(refusal.manifest.integrator_layouts)
        != layout_ids(expected_manifest.integrator_layouts)
        or layout_ids(refusal.manifest.material_layouts)
        != layout_ids(expected_manifest.material_layouts)
    ):
        return False
    expected_auxiliary = dict(expected_manifest.auxiliary_state)
    refused_auxiliary = dict(refusal.manifest.auxiliary_state)
    expected_integrators = dict(expected_manifest.integrator_state)
    refused_integrators = dict(refusal.manifest.integrator_state)
    if (
        expected_auxiliary.keys() != refused_auxiliary.keys()
        or expected_integrators.keys() != refused_integrators.keys()
        or any(
            not same_bytes(refused_auxiliary[name], expected_auxiliary[name])
            for name in expected_auxiliary
        )
        or any(
            not same_bytes(
                jax.random.key_data(refused_integrators[name]),
                jax.random.key_data(expected_integrators[name]),
            )
            if name == rng_name
            else not same_bytes(refused_integrators[name], expected_integrators[name])
            for name in expected_integrators
        )
    ):
        return False
    expected_materials = expected_state.materials
    refused_materials = refusal.state.materials
    if expected_materials is None or refused_materials is None:
        return expected_materials is refused_materials
    site = phx.equations.MaterialSiteId("steel:integration-site:0")
    try:
        expected_material = expected_materials.state(site)
        refused_material = refused_materials.state(site)
    except KeyError:
        return False
    return (
        expected_material.model_id == refused_material.model_id
        and expected_material.state_version == refused_material.state_version
        and same_bytes(expected_material.committed, refused_material.committed)
        and same_bytes(expected_material.trial, refused_material.trial)
    )


def _launch_ranks(
    phase: str,
    archive_root: Path,
    environment: dict[str, str],
    profile: str,
    /,
) -> list[dict[str, Any]]:
    from phydrax._execution_launch import (
        launch_local_processes,
        LocalProcessLaunchPlan,
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    results = launch_local_processes(
        (
            sys.executable,
            "-m",
            "tools.meshing_qualification.scenarios.cold_owner_local",
            phase,
            str(archive_root),
            profile,
        ),
        LocalProcessLaunchPlan(
            3,
            f"127.0.0.1:{port}",
        ),
        environment=environment,
        cwd=str(_REPOSITORY_ROOT),
        timeout_seconds=900.0,
    )
    records: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda value: value.process_id):
        if result.returncode != 0:
            raise RuntimeError(
                f"Owner-local FE {phase} rank {result.process_id} exited with {result.returncode}:\n"
                f"{result.stderr.decode('utf-8', errors='replace')}"
            )
        lines = [
            line
            for line in result.stdout.decode("utf-8", errors="strict").splitlines()
            if line.strip().startswith("{")
        ]
        if not lines:
            raise RuntimeError(
                f"Owner-local FE {phase} rank {result.process_id} returned no JSON evidence."
            )
        record = json.loads(lines[-1])
        if not isinstance(record, dict) or record.get("rank") != result.process_id:
            raise RuntimeError(
                f"Owner-local FE {phase} rank {result.process_id} returned malformed evidence."
            )
        records.append(record)
    return records


def _launch_serial_reference(
    archive_root: Path, environment: dict[str, str], profile: str, /
) -> dict[str, Any]:
    """Finish the independent serial oracle before launching another rank group."""
    result = subprocess.run(
        (
            sys.executable,
            "-m",
            "tools.meshing_qualification.scenarios.cold_owner_local",
            "serial-reference",
            str(archive_root),
            profile,
        ),
        cwd=str(_REPOSITORY_ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=900.0,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Owner-local FE serial reference exited with {result.returncode}:\n"
            f"{result.stderr}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise RuntimeError("Owner-local FE serial reference returned no JSON evidence.")
    record = json.loads(lines[-1])
    if (
        not isinstance(record, dict)
        or type(record.get("pid")) is not int
        or record["pid"] <= 0
        or record["pid"] == os.getpid()
    ):
        raise RuntimeError("Owner-local FE serial reference returned malformed evidence.")
    return record


def _qualify_profile(
    profile_key: str,
    temporary_root: Path,
    environment: dict[str, str],
    /,
) -> dict[str, Any]:
    source_id, requested_size, profile_name, source_graph_shares = _PROFILE_PARAMETERS[
        profile_key
    ]
    archive_root = temporary_root / profile_key
    archive_root.mkdir()
    writer = _launch_ranks("write", archive_root, environment, profile_key)
    archive_bytes = tuple(
        (archive_root / f"{profile_key}-rank-{rank}.phx").stat().st_size
        for rank in range(3)
    )
    if any(size <= 0 for size in archive_bytes):
        raise RuntimeError(f"{profile_key} producer omitted a rank-local model artifact.")
    reader = _launch_ranks("read", archive_root, environment, profile_key)
    serial_reference = _launch_serial_reference(archive_root, environment, profile_key)
    coarsened = _launch_ranks("coarsen", archive_root, environment, profile_key)
    writer_by_rank, reader_by_rank = _verify_cold_rank_roots(
        profile_key, writer, reader, coarsened, serial_reference
    )
    adaptations = _verify_cold_adaptation_parity(profile_key, writer, reader)
    _verify_restored_owner_state(profile_key, source_id, writer_by_rank, reader_by_rank)
    source_owned, target_owned, p0 = _verify_periodic_content_balance(
        profile_key, writer, reader
    )
    source_integral, continued_integral, exact_lattice_measure = (
        _verify_cold_quotient_measure(profile_key, writer, reader)
    )
    return {
        "status": "passed",
        "profile": profile_name,
        "profile_key": profile_key,
        "source": {
            "source_id": source_id,
            "source_revision": writer[0]["source_revision"],
            "requested_size": requested_size,
            "periodic_cell_basis": _CELL_BASIS.tolist(),
            "fractional_point_ids": _INPUT_POINT_IDS.tolist(),
            "fractional_points": _INPUT_FRACTIONAL_POINTS.tolist(),
            "point_owner_ranks": _INPUT_POINT_OWNERS.tolist(),
            "source_graph_target_shares": list(source_graph_shares),
            "source_topology_id": writer[0]["source_topology_id"],
            "source_geometry_id": writer[0]["source_geometry_id"],
            "source_manifest_id": writer[0]["source_manifest_id"],
            "specification_id": writer[0]["specification_id"],
            "adaptation_specification_id": writer[0]["adaptation_specification_id"],
            "adapted_topology_id": writer[0]["adapted_topology_id"],
            "adapted_geometry_id": writer[0]["adapted_geometry_id"],
            "adaptive_result_id": writer[0]["adaptive_result_id"],
            "source_content_integral": writer[0]["source_content_integral"],
            "source_content_absolute_integral": writer[0][
                "source_content_absolute_integral"
            ],
            "source_content_rounding_bound": writer[0]["source_content_rounding_bound"],
            "source_content_minimum_by_rank": writer[0]["source_content_minimum_by_rank"],
            "source_content_maximum_by_rank": writer[0]["source_content_maximum_by_rank"],
            "source_graph_plan_id": writer[0]["source_graph_plan_id"],
            "target_graph_plan_id": writer[0]["target_graph_plan_id"],
        },
        "producer_processes_exited_before_reader": True,
        "fresh_processes": True,
        "archive_bytes_by_rank": list(archive_bytes),
        "physical_cone_continuation_by_rank": [
            reader_by_rank[rank]["cone_continuation"] for rank in range(3)
        ],
        "physical_cone_archive_bytes_by_rank": [
            writer_by_rank[rank]["cone_archive_bytes"] for rank in range(3)
        ],
        "physical_cone_writer_manifest_ids_by_rank": [
            writer_by_rank[rank]["cone_restart_manifest_id"] for rank in range(3)
        ],
        **_cold_rank_root_records(writer_by_rank, reader_by_rank),
        "periodic_p0_content_oracle": {
            "field": "content",
            "field_layout_id": reader[0]["target_field_layout_ids"][1],
            "analytic_field": "sin(2*pi*(xi_0+2*xi_1))",
            "transfer_semantics": "conservative_cell_average",
            "source_owner_reduced_integral": p0.source_integral,
            "target_owner_reduced_integral": p0.target_integral,
            "source_absolute_cell_content_sum": p0.source_absolute_integral,
            "target_absolute_cell_content_sum": p0.target_absolute_integral,
            "source_integral_rounding_bound": p0.source_rounding_bound,
            "target_integral_rounding_bound": p0.target_rounding_bound,
            "summed_absolute_content_rounding_bound": p0.summed_rounding_bound,
            "source_minimum_by_rank": p0.source_minima,
            "source_maximum_by_rank": p0.source_maxima,
            "target_minimum_by_rank": p0.target_minima,
            "target_maximum_by_rank": p0.target_maxima,
            "transfer_id": reader[0]["p0_field_transfer_id"],
            "conservation_evidence_id": reader[0]["p0_conservation_evidence_id"],
            "transfer_source_integral": reader[0]["p0_transfer_source_integral"],
            "transfer_target_integral": reader[0]["p0_transfer_target_integral"],
            "conservation_defect": p0.transfer_defect,
            "conservation_bound": p0.transfer_bound,
        },
        "producer": writer,
        "reader": reader,
        "coarsening_reader": coarsened,
        "serial_coarsening_reference": serial_reference,
        **_periodic_adaptation_records(*adaptations),
        **_cold_lineage_placement_records(
            writer_by_rank, reader_by_rank, reader, source_owned, target_owned
        ),
        "scientific_oracles": {
            "source_integral": source_integral,
            "continued_integral": continued_integral,
            "independent_periodic_quotient_measure": exact_lattice_measure,
            "positive_state_minimum": reader[0]["field_minimum"],
            "accepted_time": reader[0]["accepted_time"],
            "accepted_step": reader[0]["accepted_step"],
            "source_state_ids": [
                writer_by_rank[rank]["source_state_id"] for rank in range(3)
            ],
            "restored_state_ids": [
                reader_by_rank[rank]["restored_state_id"] for rank in range(3)
            ],
            "state_transfer_max_errors": [
                reader_by_rank[rank]["state_transfer_max_error"] for rank in range(3)
            ],
            "fe_normalized_residual": reader[0]["fe_normalized_residual"],
            "signed_p0_source_integral": p0.source_integral,
            "signed_p0_target_integral": p0.target_integral,
            "signed_p0_integral_defect": p0.transfer_defect,
            "signed_p0_integral_rounding_bound": p0.summed_rounding_bound,
        },
        "collective_oracles": {
            "stale_migration_refused_without_partial_commit": True,
            "one_rank_restart_layout_refusal_without_partial_commit": True,
            "saved_source_reused_after_both_refusals": True,
            "history_clock_integrator_rng_material_rebound": True,
            "target_rebind_published": True,
            "next_compiled_fe_solve_accepted": True,
            "stale_graph_migration_refusal_diagnostics_by_rank": [
                reader_by_rank[rank]["stale_migration_refusal_diagnostics"]
                for rank in range(3)
            ],
            "invalid_bank_refusal_diagnostics_by_rank": [
                reader_by_rank[rank]["invalid_bank_refusal_diagnostics"]
                for rank in range(3)
            ],
            "rollback_evidence_by_rank": [
                {
                    "stale_refusal": reader_by_rank[rank][
                        "stale_migration_collectively_refused"
                    ],
                    "invalid_bank_refusal": reader_by_rank[rank][
                        "invalid_bank_collectively_refused"
                    ],
                    "source_reused": reader_by_rank[rank]["source_reused_after_refusal"],
                }
                for rank in range(3)
            ],
        },
        "tolerances": {
            "quotient_measure_absolute": 1.0e-10,
            "fe_normalized_residual": 2.0e-9,
            "source_and_target_integral_relative": 2.0e-9,
            "owner_local_state_transfer_absolute": 2.0e-9,
            "p0_owner_reduced_integral_rounding": p0.summed_rounding_bound,
            "p0_transaction_conservation_bound": p0.transfer_bound,
        },
    }


def _verify_cold_rank_roots(
    profile_key: str,
    writer: list[dict[str, Any]],
    reader: list[dict[str, Any]],
    coarsened: list[dict[str, Any]],
    serial_reference: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    if set(record["pid"] for record in reader).intersection(
        record["pid"] for record in coarsened
    ):
        raise RuntimeError("Live-family restore reused a refined-state producer process.")
    for record in coarsened:
        if (
            record["geometry_identity"] != serial_reference["geometry_identity"]
            or sum(record["coarsened_owner_cell_counts"])
            != serial_reference["coarse_cell_count"]
            or not record["coarsening_committed"]
            or not record["coarsening_refusal_atomic"]
            or not record["forged_transfer_claims_refused"]
            or tuple(record["forged_transfer_claims_refused"])
            != get_args(_FalseTransferClaim)
            or not record["material_history_rng_clock_preserved"]
        ):
            raise RuntimeError(
                "Cold distributed coarsening differs from its independent serial reference."
            )
    writer_by_rank = {int(record["rank"]): record for record in writer}
    reader_by_rank = {int(record["rank"]): record for record in reader}
    if tuple(sorted(writer_by_rank)) != (0, 1, 2) or tuple(sorted(reader_by_rank)) != (
        0,
        1,
        2,
    ):
        raise RuntimeError(f"{profile_key} did not report all three owner processes.")
    if set(record["pid"] for record in writer).intersection(
        record["pid"] for record in reader
    ):
        raise RuntimeError(f"{profile_key} reader reused a producer process.")
    for stage, by_rank in (
        ("producer", writer_by_rank),
        ("fresh reader", reader_by_rank),
    ):
        for field in (
            "specification_id",
            "source_graph_plan_id",
            "adaptation_specification_id",
            "target_graph_plan_id",
        ):
            if len({by_rank[rank][field] for rank in range(3)}) != 1:
                raise RuntimeError(
                    f"{profile_key} {stage} ranks disagree on typed request root {field}."
                )
    return writer_by_rank, reader_by_rank


def _verify_cold_adaptation_parity(
    profile_key: str,
    writer: list[dict[str, Any]],
    reader: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    def require_adaptation_records(
        records: list[dict[str, Any]],
        stage: str,
        /,
        record_key: str = "periodic_adaptation_transfer",
    ) -> list[dict[str, Any]]:
        adaptations = [record[record_key] for record in records]
        for rank, adaptation in enumerate(adaptations):
            if (
                not adaptation.get("accepted", False)
                or adaptation["global_source_cell_count"] <= 0
                or adaptation["global_target_cell_count"] <= 0
                or adaptation["global_topology_changed_owner_count"] <= 0
                or adaptation["global_shared_representative_winding_count"] <= 0
                or adaptation["global_constant_field_transfer_max_error"] > 1.0e-12
            ):
                raise RuntimeError(
                    f"{profile_key} {stage} rank {rank} lacks nontrivial, "
                    "constant-preserving periodic adaptation evidence."
                )
            if not adaptation.get("empty_owner", False) and (
                not adaptation.get("orbit_and_winding_identity_preserved", False)
                or not adaptation.get("transition_id")
                or not adaptation.get("vertex_stencil_id")
                or not adaptation.get("periodic_topology_id")
                or not adaptation.get("owner_directory_id")
            ):
                raise RuntimeError(
                    f"{profile_key} {stage} rank {rank} lacks exact orbit/winding transfer identity."
                )
        return adaptations

    writer_adaptation = require_adaptation_records(writer, "producer")
    reader_adaptation = require_adaptation_records(reader, "fresh reader")
    writer_pre_graph_adaptation = require_adaptation_records(
        writer, "producer pre-graph", "periodic_pre_graph_adaptation_transfer"
    )
    reader_pre_graph_adaptation = require_adaptation_records(
        reader, "fresh reader pre-graph", "periodic_pre_graph_adaptation_transfer"
    )
    for stage, written_records, restored_records in (
        ("rebound target", writer_adaptation, reader_adaptation),
        ("pre-graph target", writer_pre_graph_adaptation, reader_pre_graph_adaptation),
    ):
        for rank, (written_adaptation, restored_adaptation) in enumerate(
            zip(written_records, restored_records, strict=True)
        ):
            for field in (
                "empty_owner",
                "source_cell_count",
                "target_cell_count",
                "topology_changed",
                "transition_id",
                "vertex_stencil_id",
                "periodic_topology_id",
                "owner_directory_id",
                "orbit_and_winding_identity_preserved",
            ):
                if written_adaptation.get(field) != restored_adaptation.get(field):
                    raise RuntimeError(
                        f"{profile_key} fresh reader changed rank {rank} {stage} adaptation {field}."
                    )
            for field in (
                "global_source_cell_count",
                "global_target_cell_count",
                "global_topology_changed_owner_count",
                "global_shared_representative_winding_count",
            ):
                if written_adaptation[field] != restored_adaptation[field]:
                    raise RuntimeError(
                        f"{profile_key} fresh reader changed global {stage} adaptation {field}."
                    )
            if (
                abs(
                    written_adaptation["global_constant_field_transfer_max_error"]
                    - restored_adaptation["global_constant_field_transfer_max_error"]
                )
                > 1.0e-12
            ):
                raise RuntimeError(
                    f"{profile_key} fresh reader changed the {stage} constant-transfer oracle."
                )
    return (
        writer_adaptation,
        reader_adaptation,
        writer_pre_graph_adaptation,
        reader_pre_graph_adaptation,
    )


def _verify_restored_owner_state(
    profile_key: str,
    source_id: str,
    writer_by_rank: dict[int, dict[str, Any]],
    reader_by_rank: dict[int, dict[str, Any]],
) -> None:
    for rank in range(3):
        written = writer_by_rank[rank]
        restored = reader_by_rank[rank]
        if (
            written["profile_key"] != profile_key
            or restored["profile_key"] != profile_key
            or written["source_id"] != source_id
            or restored["source_id"] != source_id
            or written["source_state_id"] != restored["restored_state_id"]
            or written["restart_manifest_id"] != restored["restored_restart_manifest_id"]
            or written["cone_restart_manifest_id"]
            != restored["cone_restored_manifest_id"]
            or written["cone_archive_bytes"] <= 0
            or written["cone_uninterrupted"]["owned_cell_digests"]
            != restored["cone_continuation"]["owned_cell_digests"]
            or written["source_manifest_id"] != restored["source_manifest_id"]
            or written["source_geometry_id"] != restored["source_geometry_id"]
            or written["source_topology_id"] != restored["source_topology_id"]
            or written["source_revision"] != restored["source_revision"]
            or written["specification_id"] != restored["specification_id"]
            or written["adaptation_specification_id"]
            != restored["adaptation_specification_id"]
            or written["adapted_topology_id"] != restored["adapted_topology_id"]
            or written["adapted_geometry_id"] != restored["adapted_geometry_id"]
            or written["adaptive_result_id"] != restored["adaptive_result_id"]
            or written["pre_graph_adaptive_result_id"]
            != restored["pre_graph_adaptive_result_id"]
            or written["adaptive_lineage_id"] != restored["adaptive_lineage_id"]
            or written["pre_graph_lineage_id"] != restored["pre_graph_lineage_id"]
            or written["adaptive_vertex_transfer_id"]
            != restored["adaptive_vertex_transfer_id"]
            or written["pre_graph_vertex_transfer_id"]
            != restored["pre_graph_vertex_transfer_id"]
            or written["adaptive_lineage_id"] != written["pre_graph_lineage_id"]
            or written["adaptive_vertex_transfer_id"]
            != written["pre_graph_vertex_transfer_id"]
            or written["source_field_layout_ids"] != restored["source_field_layout_ids"]
            or written["source_identity_plan_ids"] != restored["source_identity_plan_ids"]
            or written["finite_element_graph_evidence_id"]
            != restored["finite_element_graph_evidence_id"]
            or written["finite_element_graph_result_id"]
            != restored["finite_element_graph_result_id"]
            or written["finite_element_graph_plan_id"]
            != restored["finite_element_graph_plan_id"]
            or written["finite_element_graph_owner_directory_id"]
            != restored["finite_element_graph_owner_directory_id"]
            or written["source_graph_plan_id"] != restored["source_graph_plan_id"]
            or written["target_graph_plan_id"] != restored["target_graph_plan_id"]
            or restored["finite_element_graph_plan_id"]
            != restored["target_graph_plan_id"]
            or restored["finite_element_graph_owner_directory_id"]
            != restored["adaptation_distribution_id"]
            or restored["graph_migration_source_directory_id"]
            != restored["adaptation_distribution_id"]
            or restored["target_topology_id"] == restored["source_topology_id"]
            or restored["adapted_topology_id"] != restored["target_topology_id"]
            or not restored["finite_element_graph_evidence_id"]
            or not restored["finite_element_graph_result_id"]
            or written["accepted_time"] != restored["restored_time"]
            or written["accepted_step"] != restored["restored_step"]
            or restored["accepted_time"] <= written["accepted_time"]
            or restored["accepted_step"] != written["accepted_step"] + 1
            or restored["next_solve_state_id"] == restored["continued_state_id"]
            or restored["next_restart_manifest_id"]
            == restored["restored_restart_manifest_id"]
        ):
            raise RuntimeError(
                f"{profile_key} rank {rank} changed its exact source or accepted-state identity."
            )
        if (
            not restored["stale_migration_collectively_refused"]
            or not restored["invalid_bank_collectively_refused"]
            or not restored["source_reused_after_refusal"]
            or not restored["history_rebound"]
            or not restored["clock_history_rebound"]
            or not restored["integrator_rebound"]
            or not restored["rng_rebound"]
            or not restored["material_rebound"]
            or not restored["rebind_published"]
            or not restored["next_fe_solve_accepted"]
            or restored["accepted_time"] <= 0.0
            or restored["field_minimum"] <= 0.0
        ):
            raise RuntimeError(
                f"{profile_key} rank {rank} lacks complete migration or next-solve evidence."
            )


class _PeriodicContentBalance(NamedTuple):
    source_integral: float
    source_absolute_integral: float
    source_rounding_bound: float
    source_minima: list[float | None]
    source_maxima: list[float | None]
    target_integral: float
    target_absolute_integral: float
    target_rounding_bound: float
    target_minima: list[float | None]
    target_maxima: list[float | None]
    summed_rounding_bound: float
    transfer_defect: float
    transfer_bound: float


def _verify_periodic_content_balance(
    profile_key: str,
    writer: list[dict[str, Any]],
    reader: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, _PeriodicContentBalance]:
    source_owned = np.asarray(writer[0]["source_owned_cell_counts"], dtype=np.int64)
    target_owned = np.asarray(reader[0]["target_owned_cell_counts"], dtype=np.int64)
    if (
        source_owned.shape != (3,)
        or target_owned.shape != (3,)
        or np.any(source_owned[:2] <= 0)
        or source_owned[2] != 0
        or np.any(target_owned[:2] != 0)
        or target_owned[2] <= 0
    ):
        raise RuntimeError(
            f"{profile_key} graph repartition did not move source owners 0/1 to target owner 2."
        )
    source_content_minima = writer[0]["source_content_minimum_by_rank"]
    source_content_maxima = writer[0]["source_content_maximum_by_rank"]
    if (
        len(source_content_minima) != 3
        or len(source_content_maxima) != 3
        or source_content_minima[2] is not None
        or source_content_maxima[2] is not None
        or any(value is None for value in source_content_minima[:2])
        or any(value is None for value in source_content_maxima[:2])
        or any(not np.isfinite(value) for value in source_content_minima[:2])
        or any(not np.isfinite(value) for value in source_content_maxima[:2])
        or max(source_content_maxima[:2]) - min(source_content_minima[:2]) <= 1.0e-8
    ):
        raise RuntimeError(
            f"{profile_key} source P0 content lacks rank-local nonconstant variation."
        )
    source_content_integral = float(writer[0]["source_content_integral"])
    source_content_absolute_integral = float(
        writer[0]["source_content_absolute_integral"]
    )
    source_content_rounding_bound = float(writer[0]["source_content_rounding_bound"])
    target_content_integral = float(reader[0]["target_content_integral"])
    target_content_absolute_integral = float(
        reader[0]["target_content_absolute_integral"]
    )
    target_content_rounding_bound = float(reader[0]["target_content_rounding_bound"])
    p0_transfer_defect = float(reader[0]["p0_transfer_conservation_defect"])
    p0_transfer_bound = float(reader[0]["p0_transfer_conservation_bound"])
    p0_summed_absolute_rounding_bound = (
        16.0
        * np.finfo(np.float64).eps
        * max(
            1.0,
            source_content_absolute_integral + target_content_absolute_integral,
        )
        * max(1, int(source_owned.sum() + target_owned.sum()) + 8)
    )
    target_content_minima = reader[0]["target_content_minimum_by_rank"]
    target_content_maxima = reader[0]["target_content_maximum_by_rank"]
    if (
        abs(float(reader[0]["source_content_integral"]) - source_content_integral)
        > source_content_rounding_bound
        or abs(
            float(reader[0]["source_content_absolute_integral"])
            - source_content_absolute_integral
        )
        > source_content_rounding_bound
        or reader[0]["source_content_minimum_by_rank"]
        != writer[0]["source_content_minimum_by_rank"]
        or reader[0]["source_content_maximum_by_rank"]
        != writer[0]["source_content_maximum_by_rank"]
        or not reader[0]["p0_transfer_conservative"]
        or not reader[0]["p0_conservation_evidence_id"]
        or not reader[0]["p0_field_transfer_id"]
        or abs(source_content_integral) > source_content_rounding_bound
        or abs(target_content_integral) > target_content_rounding_bound
        or abs(target_content_integral - source_content_integral)
        > p0_summed_absolute_rounding_bound
        or abs(p0_transfer_defect) > p0_transfer_bound
        or abs(p0_transfer_defect) > p0_summed_absolute_rounding_bound
        or abs(p0_transfer_defect - (target_content_integral - source_content_integral))
        > p0_summed_absolute_rounding_bound
        or len(target_content_minima) != 3
        or len(target_content_maxima) != 3
        or target_content_minima[0] is not None
        or target_content_minima[1] is not None
        or target_content_maxima[0] is not None
        or target_content_maxima[1] is not None
        or target_content_minima[2] is None
        or target_content_maxima[2] is None
        or not np.isfinite(target_content_minima[2])
        or not np.isfinite(target_content_maxima[2])
        or target_content_maxima[2] - target_content_minima[2] <= 1.0e-8
    ):
        raise RuntimeError(
            f"{profile_key} conservative signed periodic P0 content failed its owner-reduced rounding oracle."
        )
    return (
        source_owned,
        target_owned,
        _PeriodicContentBalance(
            source_integral=source_content_integral,
            source_absolute_integral=source_content_absolute_integral,
            source_rounding_bound=source_content_rounding_bound,
            source_minima=source_content_minima,
            source_maxima=source_content_maxima,
            target_integral=target_content_integral,
            target_absolute_integral=target_content_absolute_integral,
            target_rounding_bound=target_content_rounding_bound,
            target_minima=target_content_minima,
            target_maxima=target_content_maxima,
            summed_rounding_bound=p0_summed_absolute_rounding_bound,
            transfer_defect=p0_transfer_defect,
            transfer_bound=p0_transfer_bound,
        ),
    )


def _verify_cold_quotient_measure(
    profile_key: str,
    writer: list[dict[str, Any]],
    reader: list[dict[str, Any]],
) -> tuple[float, float, float]:
    source_integral = float(writer[0]["source_integral"])
    continued_integral = float(reader[0]["continued_integral"])
    quotient_measure = float(reader[0]["domain_measure"])
    exact_lattice_measure = abs(float(np.linalg.det(_CELL_BASIS)))
    if (
        abs(quotient_measure - exact_lattice_measure) > 1.0e-10
        or abs(source_integral - quotient_measure)
        > 2.0e-9 * max(1.0, abs(quotient_measure))
        or abs(continued_integral - quotient_measure)
        > 2.0e-9 * max(1.0, abs(quotient_measure))
        or abs(source_integral - continued_integral)
        > 2.0e-9 * max(1.0, abs(quotient_measure))
    ):
        raise RuntimeError(
            f"{profile_key} failed its independent quotient-measure or solve-balance oracle."
        )
    return source_integral, continued_integral, exact_lattice_measure


def _cold_rank_root_records(
    writer_by_rank: dict[int, dict[str, Any]],
    reader_by_rank: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "typed_request_roots": {
            "specification_ids_by_writer_rank": [
                writer_by_rank[rank]["specification_id"] for rank in range(3)
            ],
            "specification_ids_by_reader_rank": [
                reader_by_rank[rank]["specification_id"] for rank in range(3)
            ],
            "adaptation_specification_ids_by_writer_rank": [
                writer_by_rank[rank]["adaptation_specification_id"] for rank in range(3)
            ],
            "adaptation_specification_ids_by_reader_rank": [
                reader_by_rank[rank]["adaptation_specification_id"] for rank in range(3)
            ],
            "source_graph_plan_ids_by_writer_rank": [
                writer_by_rank[rank]["source_graph_plan_id"] for rank in range(3)
            ],
            "source_graph_plan_ids_by_reader_rank": [
                reader_by_rank[rank]["source_graph_plan_id"] for rank in range(3)
            ],
            "target_graph_plan_ids_by_writer_rank": [
                writer_by_rank[rank]["target_graph_plan_id"] for rank in range(3)
            ],
            "target_graph_plan_ids_by_reader_rank": [
                reader_by_rank[rank]["target_graph_plan_id"] for rank in range(3)
            ],
        },
        "finite_element_graph_partition": {
            "evidence_ids_by_writer_rank": [
                writer_by_rank[rank]["finite_element_graph_evidence_id"]
                for rank in range(3)
            ],
            "evidence_ids_by_reader_rank": [
                reader_by_rank[rank]["finite_element_graph_evidence_id"]
                for rank in range(3)
            ],
            "result_ids_by_writer_rank": [
                writer_by_rank[rank]["finite_element_graph_result_id"]
                for rank in range(3)
            ],
            "result_ids_by_reader_rank": [
                reader_by_rank[rank]["finite_element_graph_result_id"]
                for rank in range(3)
            ],
            "plan_ids_by_writer_rank": [
                writer_by_rank[rank]["finite_element_graph_plan_id"] for rank in range(3)
            ],
            "plan_ids_by_reader_rank": [
                reader_by_rank[rank]["finite_element_graph_plan_id"] for rank in range(3)
            ],
            "owner_directory_ids_by_writer_rank": [
                writer_by_rank[rank]["finite_element_graph_owner_directory_id"]
                for rank in range(3)
            ],
            "owner_directory_ids_by_reader_rank": [
                reader_by_rank[rank]["finite_element_graph_owner_directory_id"]
                for rank in range(3)
            ],
        },
        "finite_element_dof_identity_plans": {
            "source_layout_ids_by_writer_rank": [
                writer_by_rank[rank]["source_field_layout_ids"] for rank in range(3)
            ],
            "source_layout_ids_by_reader_rank": [
                reader_by_rank[rank]["source_field_layout_ids"] for rank in range(3)
            ],
            "source_plan_ids_by_writer_rank": [
                writer_by_rank[rank]["source_identity_plan_ids"] for rank in range(3)
            ],
            "source_plan_ids_by_reader_rank": [
                reader_by_rank[rank]["source_identity_plan_ids"] for rank in range(3)
            ],
            "target_layout_ids_by_rank": [
                reader_by_rank[rank]["target_field_layout_ids"] for rank in range(3)
            ],
            "target_plan_ids_by_rank": [
                reader_by_rank[rank]["target_identity_plan_ids"] for rank in range(3)
            ],
        },
    }


def _periodic_adaptation_records(
    writer_adaptation: list[dict[str, Any]],
    reader_adaptation: list[dict[str, Any]],
    writer_pre_graph_adaptation: list[dict[str, Any]],
    reader_pre_graph_adaptation: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "periodic_adaptation_transfer": {
            "producer": writer_adaptation,
            "fresh_reader": reader_adaptation,
            "global_source_cell_count": writer_adaptation[0]["global_source_cell_count"],
            "global_target_cell_count": writer_adaptation[0]["global_target_cell_count"],
            "global_topology_changed_owner_count": writer_adaptation[0][
                "global_topology_changed_owner_count"
            ],
            "global_shared_representative_winding_count": writer_adaptation[0][
                "global_shared_representative_winding_count"
            ],
            "global_constant_field_transfer_max_error": writer_adaptation[0][
                "global_constant_field_transfer_max_error"
            ],
            "transition_ids": [
                record.get("transition_id") for record in writer_adaptation
            ],
            "vertex_stencil_ids": [
                record.get("vertex_stencil_id") for record in writer_adaptation
            ],
            "periodic_topology_ids": [
                record.get("periodic_topology_id") for record in writer_adaptation
            ],
        },
        "periodic_pre_graph_adaptation_transfer": {
            "producer": writer_pre_graph_adaptation,
            "fresh_reader": reader_pre_graph_adaptation,
            "global_source_cell_count": writer_pre_graph_adaptation[0][
                "global_source_cell_count"
            ],
            "global_target_cell_count": writer_pre_graph_adaptation[0][
                "global_target_cell_count"
            ],
            "global_topology_changed_owner_count": writer_pre_graph_adaptation[0][
                "global_topology_changed_owner_count"
            ],
            "global_shared_representative_winding_count": writer_pre_graph_adaptation[0][
                "global_shared_representative_winding_count"
            ],
        },
    }


def _cold_lineage_placement_records(
    writer_by_rank: dict[int, dict[str, Any]],
    reader_by_rank: dict[int, dict[str, Any]],
    reader: list[dict[str, Any]],
    source_owned: np.ndarray,
    target_owned: np.ndarray,
) -> dict[str, Any]:
    return {
        "adaptive_result_identity": {
            "pre_graph_result_ids_by_writer_rank": [
                writer_by_rank[rank]["pre_graph_adaptive_result_id"] for rank in range(3)
            ],
            "pre_graph_result_ids_by_reader_rank": [
                reader_by_rank[rank]["pre_graph_adaptive_result_id"] for rank in range(3)
            ],
            "rebound_result_ids_by_writer_rank": [
                writer_by_rank[rank]["adaptive_result_id"] for rank in range(3)
            ],
            "rebound_result_ids_by_reader_rank": [
                reader_by_rank[rank]["adaptive_result_id"] for rank in range(3)
            ],
            "pre_graph_lineage_ids_by_rank": [
                writer_by_rank[rank]["pre_graph_lineage_id"] for rank in range(3)
            ],
            "rebound_lineage_ids_by_rank": [
                writer_by_rank[rank]["adaptive_lineage_id"] for rank in range(3)
            ],
            "pre_graph_vertex_transfer_ids_by_rank": [
                writer_by_rank[rank]["pre_graph_vertex_transfer_id"] for rank in range(3)
            ],
            "rebound_vertex_transfer_ids_by_rank": [
                writer_by_rank[rank]["adaptive_vertex_transfer_id"] for rank in range(3)
            ],
            "target_view_ids_by_rank": [
                reader_by_rank[rank]["target_view_id"] for rank in range(3)
            ],
            "target_distribution_ids_by_rank": [
                reader_by_rank[rank]["target_distribution_id"] for rank in range(3)
            ],
        },
        "placement_oracles": {
            "source_owned_cell_counts_by_rank": source_owned.tolist(),
            "target_owned_cell_counts_by_rank": target_owned.tolist(),
            "source_distribution_id": reader[0]["source_distribution_id"],
            "target_distribution_id": reader[0]["target_distribution_id"],
            "migration_evidence_ids_by_rank": [
                reader_by_rank[rank]["graph_migration_evidence_id"] for rank in range(3)
            ],
        },
    }


def native_cold_owner_local(
    *, checkpoint: Callable[[dict[str, object]], None] | None = None
) -> dict[str, Any]:
    import jax

    from phydrax import config as phx_config
    from phydrax._config_types import RuntimeConfig

    # Do not initialize an otherwise unused coordinator backend merely to
    # inspect its size; a distributed caller is already explicitly initialized.
    if jax.distributed.is_initialized() and jax.process_count() != 1:
        raise RuntimeError(
            "Owner-local FE qualification must launch its own fresh three-process groups."
        )
    base_environment = dict(os.environ)
    for name in (
        "PHYDRAX_COORDINATOR_ADDRESS",
        "PHYDRAX_NUM_PROCESSES",
        "PHYDRAX_PROCESS_ID",
        "PHYDRAX_LOCAL_DEVICE_IDS",
        "PHYDRAX_COORDINATOR_BIND_ADDRESS",
    ):
        base_environment.pop(name, None)
    environment = phx_config.environment(
        RuntimeConfig(
            enable_x64=True,
            platforms=("cpu",),
            cpu_collectives_implementation="gloo",
        ),
        base=base_environment,
    )
    meshcore_library = os.environ.get("PHYDRAX_MESHCORE_LIBRARY")
    if meshcore_library is None:
        environment.pop("PHYDRAX_MESHCORE_LIBRARY", None)
    else:
        environment["PHYDRAX_MESHCORE_LIBRARY"] = meshcore_library
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT)
    with TemporaryDirectory(prefix="phydrax-native-cold-owner-local-fe-") as temporary:
        root = Path(temporary)
        profiles = []
        for profile_key in _PROFILE_PARAMETERS:
            profile_id = _PROFILE_PARAMETERS[profile_key][2]
            if checkpoint is not None:
                checkpoint({"profile_id": profile_id, "event": "profile-start"})
            record = _qualify_profile(profile_key, root, environment)
            profiles.append(record)
            if checkpoint is not None:
                checkpoint(
                    {
                        "profile_id": profile_id,
                        "event": "profile-complete",
                        "record": record,
                    }
                )
    if len(profiles) != len(_PROFILE_PARAMETERS) or any(
        profile["status"] != "passed" for profile in profiles
    ):
        raise RuntimeError(
            "The complete owner-local FE routine/larger profile matrix did not pass."
        )
    return {
        "status": "passed",
        "workflow": (
            "fresh-process three-owner FE source archive, owner-local topology adaptation "
            "with changed placement, restart-bank rebind, next physical solve, split-family "
            "archive, independent restore, explicit family reunification on multiple owners, "
            "and conservative accepted coarsening"
        ),
        "source_registry": (
            "tools/meshing_qualification/native_case_migration.json#distributed-lifecycle"
        ),
        "producer_processes_exited_before_each_reader": True,
        "profiles": list(profiles),
        "missing_production_contracts": [],
    }


if __name__ == "__main__" and len(sys.argv) == 4:
    phase, archive_root, profile = sys.argv[1:]
    if phase == "serial-reference":
        record = _serial_live_family_reference(profile)
        record["pid"] = os.getpid()
    else:
        record = _worker(phase, Path(archive_root), profile)
    print(json.dumps(record, sort_keys=True))
