#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""IGES 5.3 B-Rep topology, trimmed-surface, assembly, and reader entry points."""

from __future__ import annotations

import os
from functools import partial
from math import radians
from typing import assert_never

import numpy as np

from ..geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExtrusionSurface,
    LineCurve,
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ..typing import checked
from ._cad_carriers import place_curve, place_surface, RigidPlacement, surface_tag
from ._cad_certification import build_cad_import_tolerance_evidence
from ._cad_curves import (
    eval_curve_host,
    eval_surface_host,
    explicit_carrier,
    transform_pcurve,
)
from ._cad_io import CadResource, decode_cad_bytes, read_cad_file
from ._cad_policy import (
    assembly_use_label,
    CadImportPolicy,
    CadImportResult,
    CadInterchangeError,
    length_factor,
    refuse,
)
from ._cad_stage import cad_import_stage_losses, StagedCoedge
from ._healing import (
    BRepHealingDefect,
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    heal_cad_stage,
)
from ._iges_codec import (
    _decode,
    _DROPPABLE,
    _Entry,
    _FORMAT,
    _MAX_COMPOSITE_SEGMENTS,
    _real,
    _SCHEMA,
    _string,
    _UNITS,
)
from ._iges_geometry import _IgesGeometryResolver
from ._report import (
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


class _Resolver(_IgesGeometryResolver):
    """Lower the IGES entity graph to one native stage."""

    def vertex(self, pointer: int, index: int, chain: tuple[str, ...]) -> int:
        key = (pointer, index)
        if key not in self.vertices:
            entry = self.entry(pointer, chain, (502,))
            count = self.count(entry, 0)
            if not 1 <= index <= count:
                raise refuse(
                    "dangling-reference",
                    entry.name,
                    f"iges.vertex_list.index must name a listed vertex; got {index}",
                    chain,
                )
            point = self.placement(entry, chain).point(
                self.point(entry, 1 + 3 * (index - 1))
            )
            self.vertices[key] = self.stage.vertex(point, f"{entry.name}[{index}]")
        return self.vertices[key]

    def edge(self, pointer: int, index: int, chain: tuple[str, ...]) -> int:
        key = (pointer, index)
        if key not in self.edges:
            entry = self.entry(pointer, chain, (504,))
            chain = (*chain, entry.name)
            count = self.count(entry, 0)
            if not 1 <= index <= count:
                raise refuse(
                    "dangling-reference",
                    entry.name,
                    f"iges.edge_list.index must name a listed edge; got {index}",
                    chain,
                )
            base = 1 + 5 * (index - 1)
            self.active.append(pointer)
            curve_pointer = self.integer(entry, base)
            curve = self.curve(curve_pointer, chain)
            start = self.vertex(
                self.integer(entry, base + 1), self.integer(entry, base + 2), chain
            )
            end = self.vertex(
                self.integer(entry, base + 3), self.integer(entry, base + 4), chain
            )
            self.active.pop()
            label = f"{entry.name}[{index}]"
            try:
                self.edges[key] = self.stage.edge(
                    curve,
                    start,
                    end,
                    label,
                    parameter_range=self._range(self.file.entries[curve_pointer], chain),
                )
            except ValueError as error:
                raise refuse("inconsistent-geometry", label, str(error), chain) from error
        return self.edges[key]

    def parameter_curve(
        self, pointer: int, patch: AbstractSurfacePatch, chain: tuple[str, ...]
    ) -> tuple[AbstractCurve, tuple[float, float]]:
        """Decode a UV carrier and its active file interval without length-scaling parameters."""
        entry = self.entry(pointer, chain, (100, 102, 104, 110, 126))
        if entry.entity_type == 102:
            self._admit_composite(pointer, chain)
            pieces = self.parameter_segments(pointer, patch, chain)
            if len(pieces) != 1:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    "iges.pcurve.segments must contain one coedge carrier; got multiple segments",
                    (*chain, entry.name),
                )
            return pieces[0]
        factor = self.factor
        self.factor = 1.0
        try:
            curve = self.curve(pointer, chain)
            domain = self._range(self.file.entries[pointer], chain)
        finally:
            self.factor = factor
        match curve:
            case LineCurve():
                points = eval_curve_host(curve, np.asarray(domain, dtype=np.float64))[
                    :, :2
                ]
                result: BSplineCurve | CircleCurve | EllipseCurve = BSplineCurve(
                    points,
                    np.ones(2, dtype=np.float64),
                    [domain[0], domain[0], domain[1], domain[1]],
                    1,
                )
            case BSplineCurve():
                result = BSplineCurve(
                    np.asarray(curve.control_points, dtype=np.float64)[:, :2],
                    curve.weights,
                    curve.knots,
                    curve.degree,
                )
            case CircleCurve():
                result = CircleCurve(
                    np.asarray(curve.center, dtype=np.float64)[:2],
                    np.asarray(curve.first_axis, dtype=np.float64)[:2],
                    np.asarray(curve.second_axis, dtype=np.float64)[:2],
                    curve.radius,
                )
            case EllipseCurve():
                result = EllipseCurve(
                    np.asarray(curve.center, dtype=np.float64)[:2],
                    np.asarray(curve.first_axis, dtype=np.float64)[:2],
                    np.asarray(curve.second_axis, dtype=np.float64)[:2],
                    curve.first_radius,
                    curve.second_radius,
                )
            case _:
                raise refuse(
                    "unsupported-entity",
                    f"D{pointer}",
                    f"iges.pcurve.carrier must have a supported UV representation; got {type(curve).__name__}",
                    chain,
                )
        while isinstance(patch, OffsetSurface):
            patch = patch.base
        angular = radians(1.0)
        match patch:
            case PlanePatch():
                factors = (factor, factor)
            case CylinderPatch() | ConePatch():
                factors = (angular, factor)
            case SpherePatch() | TorusPatch():
                factors = (angular, angular)
            case RevolutionSurface():
                factors = (-1.0, 1.0)
            case ExtrusionSurface():
                u_factor = (
                    factor
                    if isinstance(explicit_carrier(patch.curve), LineCurve)
                    else 1.0
                )
                factors = (u_factor, 1.0)
            case _:
                factors = (1.0, 1.0)
        revolution = isinstance(patch, RevolutionSurface)
        if revolution or isinstance(patch, TorusPatch):
            match result:
                case BSplineCurve():
                    result = BSplineCurve(
                        np.asarray(result.control_points, dtype=np.float64)[:, ::-1],
                        result.weights,
                        result.knots,
                        result.degree,
                    )
                case CircleCurve():
                    result = CircleCurve(
                        np.asarray(result.center, dtype=np.float64)[::-1],
                        np.asarray(result.first_axis, dtype=np.float64)[::-1],
                        np.asarray(result.second_axis, dtype=np.float64)[::-1],
                        result.radius,
                    )
                case EllipseCurve():
                    result = EllipseCurve(
                        np.asarray(result.center, dtype=np.float64)[::-1],
                        np.asarray(result.first_axis, dtype=np.float64)[::-1],
                        np.asarray(result.second_axis, dtype=np.float64)[::-1],
                        result.first_radius,
                        result.second_radius,
                    )
                case _:
                    assert_never(result)
        try:
            return (
                transform_pcurve(
                    result,
                    factors,
                    1.0,
                    (2.0 * np.pi, 0.0) if revolution else (0.0, 0.0),
                ),
                domain,
            )
        except ValueError as error:
            raise refuse(
                "unsupported-entity", f"D{pointer}", str(error), chain
            ) from error

    def align_parameter_curve(
        self,
        curve: AbstractCurve,
        domain: tuple[float, float],
        edge: int,
        patch: AbstractSurfacePatch,
    ) -> AbstractCurve:
        first, last = self.stage.edge_ranges[edge]
        if isinstance(curve, BSplineCurve):
            lower, upper = domain
            samples = np.asarray((0.0, 0.25, 0.5, 0.75, 1.0), dtype=np.float64)
            uv_pts = eval_curve_host(curve, lower + samples * (upper - lower))
            world = eval_surface_host(patch, uv_pts)
            carrier_index = self.stage.edge_curves[edge]
            carrier = self.stage.curves[carrier_index]
            reference = eval_curve_host(carrier, first + samples * (last - first))
            forward_error = float(np.max(np.linalg.norm(world - reference, axis=1)))
            reverse_error = float(np.max(np.linalg.norm(world[::-1] - reference, axis=1)))
            reverse = reverse_error < forward_error
            if reverse:
                points, weights = (
                    np.asarray(curve.control_points, dtype=np.float64)[::-1],
                    np.asarray(curve.weights, dtype=np.float64)[::-1],
                )
                knots = lower + upper - np.asarray(curve.knots, dtype=np.float64)[::-1]
            else:
                points, weights, knots = (
                    curve.control_points,
                    curve.weights,
                    np.asarray(curve.knots, dtype=np.float64),
                )
            if reverse or (lower, upper) != (first, last):
                return BSplineCurve(
                    points,
                    weights,
                    first + (knots - lower) * ((last - first) / (upper - lower)),
                    curve.degree,
                )
        return curve

    def loop(
        self, pointer: int, patch: AbstractSurfacePatch, chain: tuple[str, ...]
    ) -> list[StagedCoedge]:
        entry = self.entry(pointer, chain, (508,))
        chain = (*chain, entry.name)
        self.active.append(pointer)
        count = self.count(entry, 0)
        position = 1
        coedges = []
        for _ in range(count):
            kind = self.integer(entry, position)
            list_pointer = self.integer(entry, position + 1)
            index = self.integer(entry, position + 2)
            agrees = self.integer(entry, position + 3)
            curves = self.integer(entry, position + 4)
            if curves < 0 or agrees not in (0, 1) or kind not in (0, 1):
                raise refuse(
                    "malformed",
                    entry.name,
                    "iges.loop.edge_record must contain a valid edge use; got malformed parameters",
                    chain,
                )
            if curves > 1:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    "iges.loop.pcurve must contain one segment; got a multi-segment carrier",
                    chain,
                )
            parameter = (
                self.parameter_curve(self.integer(entry, position + 6), patch, chain)
                if curves
                else None
            )
            pcurve, domain = parameter if parameter is not None else (None, None)
            position += 5 + 2 * curves
            if kind == 1:
                vertex = self.vertex(list_pointer, index, chain)
                if pcurve is None or domain is None:
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        "iges.loop.vertex_use must have a bounded p-curve; got an unbounded carrier",
                        chain,
                    )
                if (
                    isinstance(pcurve, BSplineCurve)
                    and pcurve.degree == 1
                    and len(pcurve.control_points) == 2
                ):
                    points = np.asarray(pcurve.control_points, dtype=np.float64)
                    delta = points[1] - points[0]
                    moving = int(np.argmax(np.abs(delta)))
                    period = patch.periods[moving]
                    if (
                        period is not None
                        and abs(float(delta[moving])) == period
                        and delta[1 - moving] == 0.0
                    ):
                        lower, upper = domain
                        pcurve = BSplineCurve(
                            points,
                            pcurve.weights,
                            (np.asarray(pcurve.knots, dtype=np.float64) - lower)
                            * (period / (upper - lower)),
                            pcurve.degree,
                        )
                        domain = (0.0, period)
                edge = self.stage.degenerate(vertex, *domain)
                agrees = 1
            else:
                edge = self.edge(list_pointer, index, chain)
                if pcurve is not None:
                    if domain is None:
                        raise RuntimeError("IGES loop parameter curve lost its domain.")
                    pcurve = self.align_parameter_curve(pcurve, domain, edge, patch)
            coedges.append(
                StagedCoedge(
                    edge,
                    1 if agrees else -1,
                    pcurve,
                    f"{entry.name}[{len(coedges)}]",
                    origin="absent" if pcurve is None else "file",
                )
            )
        self.active.pop()
        if not coedges:
            raise refuse(
                "malformed",
                entry.name,
                "iges.loop.edges must be nonempty; got no edges",
                chain,
            )
        return coedges

    def face(self, pointer: int, orientation: int, chain: tuple[str, ...]) -> int:
        entry = self.entry(pointer, chain, (510,))
        chain = (*chain, entry.name)
        self.active.append(pointer)
        patch = self.surface(self.integer(entry, 0), chain)
        count = self.count(entry, 1)
        outer = self.integer(entry, 2)
        loops = [
            self.loop(self.integer(entry, 3 + k), patch, chain) for k in range(count)
        ]
        self.active.pop()
        if not loops:
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.face.loops must be nonempty; got no loops",
                chain,
            )
        face = self.stage.face(
            patch,
            loops,
            orientation,
            entry.entity_label or surface_tag(patch),
            entry.name,
            outer_known=outer == 1,
        )
        self.place_faces([face], self.placement(entry, chain), entry.name)
        return face

    def shell(self, pointer: int, sign: int, closed: bool, chain: tuple[str, ...]) -> int:
        entry = self.entry(pointer, chain, (514,))
        chain = (*chain, entry.name)
        self.active.append(pointer)
        count = self.count(entry, 0)
        faces = []
        for k in range(count):
            agrees = self.integer(entry, 2 + 2 * k)
            faces.append(
                self.face(
                    self.integer(entry, 1 + 2 * k), sign * (1 if agrees else -1), chain
                )
            )
        self.active.pop()
        if not faces:
            raise refuse(
                "malformed",
                entry.name,
                "iges.shell.faces must be nonempty; got no faces",
                chain,
            )
        self.place_faces(faces, self.placement(entry, chain), entry.name)
        self.stage.shells.append((faces, closed))
        return len(self.stage.shells) - 1

    def place_faces(
        self, faces: list[int], placement: RigidPlacement, label: str
    ) -> None:
        if placement.is_identity:
            return
        if not placement.proper:
            raise refuse(
                "unsupported-entity",
                label,
                "iges.subshape.placement must be proper rigid; got a reflection",
                (label,),
            )
        vertices: dict[int, int] = {}
        edges: dict[int, int] = {}
        for face in faces:
            staged = self.stage.faces[face]
            staged.patch = place_surface(staged.patch, placement, label)
            for loop in staged.loops:
                for coedge in loop:
                    original = coedge.edge
                    if original not in edges:
                        ends = self.stage.edge_vertices[original]
                        for vertex in ends:
                            if vertex not in vertices:
                                vertices[vertex] = self.stage.vertex(
                                    placement.point(self.stage.vertices[vertex]), label
                                )
                        first, last = self.stage.edge_ranges[original]
                        curve = self.stage.edge_curves[original]
                        if curve < 0:
                            edges[original] = self.stage.degenerate(
                                vertices[ends[0]], first, last
                            )
                        else:
                            edges[original] = self.stage.edge(
                                place_curve(self.stage.curves[curve], placement, label),
                                vertices[ends[0]],
                                vertices[ends[1]],
                                label,
                                parameter_range=(first, last),
                            )
                    coedge.edge = edges[original]

    def solid(self, entry: _Entry, chain: tuple[str, ...] = ()) -> int:
        if entry.number in self.solid_indices:
            return self.solid_indices[entry.number]
        entry = self.entry(entry.number, chain, (186,))
        chain = (*chain, entry.name)
        self.active.append(entry.number)
        outer_sign = 1 if self.integer(entry, 1) else -1
        shells = [self.shell(self.integer(entry, 0), outer_sign, True, chain)]
        voids = self.count(entry, 2)
        for k in range(voids):
            sign = 1 if self.integer(entry, 4 + 2 * k) else -1
            shells.append(self.shell(self.integer(entry, 3 + 2 * k), sign, True, chain))
        self.active.pop()
        index = len(self.stage.solids)
        self.stage.solids.append(shells)
        self.solid_indices[entry.number] = index
        return index

    def assembly_graph(self) -> BRepAssemblyGraph:
        definition_entries = tuple(
            sorted(
                (
                    entry
                    for entry in self.file.entries.values()
                    if entry.entity_type == 308
                ),
                key=lambda entry: entry.number,
            )
        )
        instance_entries = tuple(
            sorted(
                (
                    entry
                    for entry in self.file.entries.values()
                    if entry.entity_type == 408
                ),
                key=lambda entry: entry.number,
            )
        )
        if (
            not definition_entries
            and not instance_entries
            and all(
                entry.transform == 0
                for entry in self.file.entries.values()
                if entry.entity_type == 186
            )
        ):
            graph = BRepAssemblyGraph.single_solids(len(self.stage.solids))
            self.stage.assembly_graph = graph
            return graph

        definition_ids = {
            entry.number: f"iges-definition-D{entry.number}"
            for entry in definition_entries
        }
        (
            children,
            links,
            referenced_entities,
            referenced_definitions,
            instance_placements,
            definition_placements,
        ) = self._bind_iges_assembly_entries(definition_entries, instance_entries)
        _require_acyclic_assembly_definitions(definition_ids, links)

        definitions: list[BRepAssemblyDefinition] = []
        identity = BRepAffinePlacement.identity()
        solid_placements: dict[int, BRepAffinePlacement] = {}
        for definition in definition_entries:
            definition_id = definition_ids[definition.number]
            parent_placement = definition_placements[definition.number]
            uses: list[BRepAssemblyUse] = []
            for index, child in enumerate(children[definition.number]):
                chain = (definition.name, child.name)
                if child.entity_type == 186:
                    solid = self.solid_indices.get(child.number)
                    if solid is None:
                        raise refuse(
                            "inconsistent-geometry",
                            child.name,
                            "An IGES assembly use refers to a solid that was not staged.",
                            chain,
                        )
                    placement = solid_placements.get(child.number)
                    if placement is None:
                        placement = self._exact_entry_placement(child, chain)
                        solid_placements[child.number] = placement
                    use = BRepAssemblyUse(
                        f"iges-use-D{definition.number}-child-{index}-D{child.number}",
                        parent_placement.compose(placement),
                        solid_index=solid,
                    )
                elif child.entity_type == 308:
                    use = BRepAssemblyUse(
                        f"iges-use-D{definition.number}-child-{index}-D{child.number}",
                        parent_placement,
                        definition_id=definition_ids[child.number],
                    )
                elif child.entity_type == 408:
                    target = self.integer(child, 0)
                    use = BRepAssemblyUse(
                        f"iges-use-D{child.number}-from-D{definition.number}-child-{index}",
                        parent_placement.compose(instance_placements[child.number]),
                        definition_id=definition_ids[target],
                    )
                else:
                    raise RuntimeError("Validated IGES subfigure child changed type.")
                uses.append(use)
                self.stage.provenance.append(
                    (
                        assembly_use_label(definition_id, use.use_id),
                        f"{definition.name} -> {child.name}",
                    )
                )
            definitions.append(BRepAssemblyDefinition(definition_id, tuple(uses)))
            self.stage.provenance.append(
                (f"assembly-definition:{definition_id}", definition.name)
            )

        root_rows: list[tuple[int, BRepAssemblyUse]] = []
        for instance in instance_entries:
            if instance.number in referenced_entities:
                continue
            target = self.integer(instance, 0)
            use = BRepAssemblyUse(
                f"iges-root-D{instance.number}",
                instance_placements[instance.number],
                definition_id=definition_ids[target],
            )
            root_rows.append((instance.number, use))
            self.stage.provenance.append(
                (assembly_use_label(None, use.use_id), f"root instance {instance.name}")
            )

        for definition in definition_entries:
            if (
                definition.number in referenced_definitions
                or definition.number in referenced_entities
            ):
                continue
            use_id = f"iges-root-D{definition.number}"
            use = BRepAssemblyUse(
                use_id, identity, definition_id=definition_ids[definition.number]
            )
            root_rows.append((definition.number, use))
            self.stage.provenance.append(
                (assembly_use_label(None, use_id), f"root definition {definition.name}")
            )

        for entry in sorted(
            (value for value in self.file.entries.values() if value.entity_type == 186),
            key=lambda value: value.number,
        ):
            if entry.number in referenced_entities:
                continue
            solid = self.solid_indices.get(entry.number)
            if solid is None:
                raise refuse(
                    "inconsistent-geometry",
                    entry.name,
                    "An IGES root solid was not staged.",
                    (entry.name,),
                )
            placement = solid_placements.get(entry.number)
            if placement is None:
                placement = self._exact_entry_placement(entry, (entry.name,))
                solid_placements[entry.number] = placement
            use_id = f"iges-root-D{entry.number}"
            use = BRepAssemblyUse(use_id, placement, solid_index=solid)
            root_rows.append((entry.number, use))
            self.stage.provenance.append(
                (assembly_use_label(None, use_id), f"root solid {entry.name}")
            )

        graph = BRepAssemblyGraph(
            tuple(use for _, use in sorted(root_rows, key=lambda row: row[0])),
            tuple(definitions),
            len(self.stage.solids),
        )

        _require_proper_iges_occurrence_orientation(graph)
        self.stage.assembly_graph = graph
        return graph

    def _bind_iges_assembly_entries(
        self,
        definition_entries: tuple[_Entry, ...],
        instance_entries: tuple[_Entry, ...],
    ) -> tuple[
        dict[int, tuple[_Entry, ...]],
        dict[int, tuple[int, ...]],
        set[int],
        set[int],
        dict[int, BRepAffinePlacement],
        dict[int, BRepAffinePlacement],
    ]:
        children: dict[int, tuple[_Entry, ...]] = {}
        links: dict[int, tuple[int, ...]] = {}
        referenced_entities: set[int] = set()
        referenced_definitions: set[int] = set()
        instance_placements: dict[int, BRepAffinePlacement] = {}
        definition_placements: dict[int, BRepAffinePlacement] = {}

        for instance in instance_entries:
            chain = (instance.name,)
            self.entry(instance.number, (), (408,))
            target = self.integer(instance, 0)
            self.entry(target, chain, (308,))
            referenced_definitions.add(target)
            instance_placements[instance.number] = self._exact_instance_placement(
                instance, chain
            )

        for definition in definition_entries:
            chain = (definition.name,)
            self.entry(definition.number, (), (308,))
            declared_depth = self.integer(definition, 0)
            if declared_depth < 0:
                raise refuse(
                    "malformed",
                    definition.name,
                    f"iges.subfigure.depth must be nonnegative; got {declared_depth}",
                    chain,
                )
            definition_placements[definition.number] = self._exact_entry_placement(
                definition, chain
            )
            count = self.count(definition, 2)
            child_entries = tuple(
                self.entry(
                    self.integer(definition, 3 + index),
                    chain,
                    (186, 308, 408),
                )
                for index in range(count)
            )
            children[definition.number] = child_entries
            definition_links: list[int] = []
            for child in child_entries:
                referenced_entities.add(child.number)
                if child.entity_type == 308:
                    definition_links.append(child.number)
                    referenced_definitions.add(child.number)
                elif child.entity_type == 408:
                    target = self.integer(child, 0)
                    self.entry(target, (*chain, child.name), (308,))
                    instance_placements[child.number] = self._exact_instance_placement(
                        child, (*chain, child.name)
                    )
                    definition_links.append(target)
                    referenced_definitions.add(target)
            links[definition.number] = tuple(definition_links)
        return (
            children,
            links,
            referenced_entities,
            referenced_definitions,
            instance_placements,
            definition_placements,
        )

    def trimmed_face(self, entry: _Entry) -> None:
        chain = (entry.name,)
        self.active.append(entry.number)
        patch = self.surface(self.integer(entry, 0), chain)
        if self.integer(entry, 1) == 0:
            loops = [self.stage.natural_loop(patch, entry.name)]
        else:
            loops = [self.boundary(self.integer(entry, 3), patch, chain)]
        loops.extend(
            self.boundary(self.integer(entry, 4 + k), patch, chain)
            for k in range(self.count(entry, 2))
        )
        self.active.pop()
        face = self.stage.face(
            patch,
            loops,
            1,
            surface_tag(patch),
            entry.name,
            outer_known=True,
            loops_by_containment=True,
        )
        self.place_faces([face], self.placement(entry, chain), entry.name)

    def boundary(
        self, pointer: int, patch: AbstractSurfacePatch, chain: tuple[str, ...]
    ) -> list[StagedCoedge]:
        entry = self.entry(pointer, chain, (142,))
        chain = (*chain, entry.name)
        self.active.append(pointer)
        model_curve = self.integer(entry, 3, 0)
        if model_curve == 0:
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.boundary.model_curve must be present; got no model-space curve",
                chain,
            )
        self._admit_composite(model_curve, chain)
        segments = self._segments(model_curve, chain)
        parameter_pointer = self.integer(entry, 2, 0)
        if parameter_pointer:
            self._admit_composite(parameter_pointer, chain)
        parameters = (
            self.parameter_segments(parameter_pointer, patch, chain)
            if parameter_pointer
            else [None] * len(segments)
        )
        if len(parameters) != len(segments):
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.boundary.segmentation must agree in model and parameter space; got differing segments",
                chain,
            )
        self.active.pop()
        coedges = []
        points = [
            eval_curve_host(curve, np.asarray((first, last), dtype=np.float64))
            for curve, first, last in segments
        ]
        tolerance = self.stage.staging_tolerance
        vertices: list[int] = []
        for index, ends in enumerate(points):
            start = vertices[-1] if vertices else self.stage.vertex(ends[0], entry.name)
            closing = index == len(points) - 1
            if closing:
                end = vertices[0] if vertices else start
                reference = points[0][0]
                gap = float(np.linalg.norm(ends[1] - reference))
                if gap > tolerance:
                    if self.healing_policy is not None:
                        defect = BRepHealingDefect(
                            entry.name,
                            "vertex-gap",
                            gap,
                            tolerance,
                            f"IGES boundary closing gap {gap:.3e} exceeds tolerance {tolerance:.3e}.",
                        )
                        raise BRepHealingFailure(
                            defect.message,
                            defects=(defect,),
                            entity=entry.name,
                            chain=chain,
                            stage=self.stage,
                        )
                    raise refuse(
                        "inconsistent-geometry",
                        entry.name,
                        "iges.boundary.endpoints must close the loop; got an open boundary",
                        chain,
                    )
            else:
                gap = float(np.linalg.norm(ends[1] - points[index + 1][0]))
                if gap > tolerance:
                    if self.healing_policy is not None:
                        defect = BRepHealingDefect(
                            entry.name,
                            "vertex-gap",
                            gap,
                            tolerance,
                            f"IGES boundary segment gap {gap:.3e} exceeds tolerance {tolerance:.3e}.",
                        )
                        raise BRepHealingFailure(
                            defect.message,
                            defects=(defect,),
                            entity=entry.name,
                            chain=chain,
                            stage=self.stage,
                        )
                    raise refuse(
                        "inconsistent-geometry",
                        entry.name,
                        "iges.boundary.segments must connect at their endpoints; got disconnected segments",
                        chain,
                    )
                end = self.stage.vertex(ends[1], entry.name)
            if not vertices:
                vertices.append(start)
            vertices.append(end)
            curve = segments[index][0]
            label = f"{entry.name}[{index}]"
            try:
                edge = self.stage.edge(
                    curve, start, end, label, parameter_range=segments[index][1:]
                )
            except ValueError as error:
                raise refuse("inconsistent-geometry", label, str(error), chain) from error
            parameter = parameters[index]
            if parameter is None:
                pcurve = None
            else:
                pcurve, domain = parameter
                pcurve = self.align_parameter_curve(pcurve, domain, edge, patch)
            coedges.append(
                StagedCoedge(
                    edge,
                    1,
                    pcurve,
                    label,
                    origin="absent" if pcurve is None else "file",
                )
            )
        return coedges

    def _admit_composite(self, pointer: int, chain: tuple[str, ...]) -> None:
        active: set[int] = set()
        leaf_counts: dict[int, int] = {}
        child_lists: dict[int, tuple[int, ...]] = {}
        pending: list[tuple[int, tuple[str, ...], bool]] = [(pointer, chain, False)]
        allowed = (100, 102, 104, 110, 126)
        while pending:
            current, current_chain, exiting = pending.pop()
            entry = self.entry(current, current_chain, allowed)
            if entry.entity_type != 102:
                leaf_counts[current] = 1
                continue
            if exiting:
                active.remove(current)
                total = 0
                for child in child_lists[current]:
                    total += leaf_counts[child]
                    if total > _MAX_COMPOSITE_SEGMENTS:
                        raise refuse(
                            "limit",
                            entry.name,
                            f"iges.composite_curve expansion exceeds maximum segment budget ({_MAX_COMPOSITE_SEGMENTS}).",
                            current_chain,
                        )
                leaf_counts[current] = total
                continue
            if current in active:
                raise refuse(
                    "cyclic-reference",
                    entry.name,
                    "iges.composite_curve references must be acyclic.",
                    current_chain,
                )
            if current in leaf_counts:
                continue
            active.add(current)
            pending.append((current, current_chain, True))
            child_chain = (*current_chain, entry.name)
            children = tuple(
                self.integer(entry, 1 + index) for index in range(self.count(entry, 0))
            )
            child_lists[current] = children
            pending.extend((child, child_chain, False) for child in reversed(children))

    def parameter_segments(
        self, pointer: int, patch: AbstractSurfacePatch, chain: tuple[str, ...]
    ) -> list[tuple[AbstractCurve, tuple[float, float]]]:
        self._admit_composite(pointer, chain)
        result: list[tuple[AbstractCurve, tuple[float, float]]] = []
        leaf_cache: dict[int, tuple[AbstractCurve, tuple[float, float]]] = {}
        pending = [(pointer, chain)]
        while pending:
            current, current_chain = pending.pop()
            entry = self.entry(current, current_chain, (100, 102, 104, 110, 126))
            if entry.entity_type != 102:
                if len(result) >= _MAX_COMPOSITE_SEGMENTS:
                    raise refuse(
                        "limit",
                        entry.name,
                        f"iges.composite_curve expansion exceeds maximum segment budget ({_MAX_COMPOSITE_SEGMENTS}).",
                        current_chain,
                    )
                cached = leaf_cache.get(current)
                if cached is None:
                    cached = self.parameter_curve(current, patch, current_chain)
                    leaf_cache[current] = cached
                result.append(cached)
                continue
            next_chain = (*current_chain, entry.name)
            if entry.transform:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    "iges.pcurve.composite_transform must preserve one parameter frame; got a transformed composite",
                    next_chain,
                )
            children = [
                self.integer(entry, 1 + index) for index in range(self.count(entry, 0))
            ]
            pending.extend((child, next_chain) for child in reversed(children))
        return result

    def _segments(
        self, pointer: int, chain: tuple[str, ...]
    ) -> list[tuple[AbstractCurve, float, float]]:
        self._admit_composite(pointer, chain)
        result: list[tuple[AbstractCurve, float, float]] = []
        leaf_cache: dict[int, tuple[AbstractCurve, float, float]] = {}
        pending = [(pointer, chain)]
        while pending:
            current, current_chain = pending.pop()
            entry = self.entry(current, current_chain, (100, 102, 104, 110, 126))
            if entry.entity_type != 102:
                if len(result) >= _MAX_COMPOSITE_SEGMENTS:
                    raise refuse(
                        "limit",
                        entry.name,
                        f"iges.composite_curve expansion exceeds maximum segment budget ({_MAX_COMPOSITE_SEGMENTS}).",
                        current_chain,
                    )
                cached = leaf_cache.get(current)
                if cached is None:
                    curve = self.curve(current, current_chain)
                    cached = (curve, *self._range(entry, current_chain))
                    leaf_cache[current] = cached
                result.append(cached)
                continue
            next_chain = (*current_chain, entry.name)
            if not self.placement(entry, next_chain).is_identity:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    "iges.composite_curve.transform must be absent; got a transformed composite",
                    next_chain,
                )
            children = [
                self.integer(entry, 1 + index) for index in range(self.count(entry, 0))
            ]
            pending.extend((child, next_chain) for child in reversed(children))
        return result

    def compact_placed_topology(self) -> None:
        stage = self.stage
        edges = sorted(
            {
                coedge.edge
                for face in stage.faces
                for loop in face.loops
                for coedge in loop
            }
        )
        vertices = sorted(
            {vertex for edge in edges for vertex in stage.edge_vertices[edge]}
        )
        curves = sorted(
            {stage.edge_curves[edge] for edge in edges if stage.edge_curves[edge] >= 0}
        )
        edge_map = {value: index for index, value in enumerate(edges)}
        vertex_map = {value: index for index, value in enumerate(vertices)}
        curve_map = {value: index for index, value in enumerate(curves)}
        for face in stage.faces:
            for loop in face.loops:
                for coedge in loop:
                    coedge.edge = edge_map[coedge.edge]
        stage.edge_vertices = [
            (
                vertex_map[stage.edge_vertices[edge][0]],
                vertex_map[stage.edge_vertices[edge][1]],
            )
            for edge in edges
        ]
        stage.edge_ranges = [stage.edge_ranges[edge] for edge in edges]
        stage.edge_curves = [
            -1 if stage.edge_curves[edge] < 0 else curve_map[stage.edge_curves[edge]]
            for edge in edges
        ]
        stage.curves = [stage.curves[curve] for curve in curves]
        stage.vertices = [stage.vertices[vertex] for vertex in vertices]
        provenance = []
        for native, source in stage.provenance:
            kind, _, number = native.partition(":")
            mapping = (
                vertex_map if kind == "vertex" else edge_map if kind == "edge" else None
            )
            if mapping is None:
                provenance.append((native, source))
            elif int(number) in mapping:
                provenance.append((f"{kind}:{mapping[int(number)]}", source))
        stage.provenance = provenance
        stage.degenerate_edges = sum(value < 0 for value in stage.edge_curves)


def _resolve_iges_healing_policy(
    policy: CadImportPolicy,
    healing_policy: BRepHealingPolicy | None,
    /,
) -> BRepHealingPolicy | None:
    if healing_policy is not None and not isinstance(healing_policy, BRepHealingPolicy):
        raise TypeError(
            f"healing_policy must be BRepHealingPolicy or None; got {type(healing_policy).__name__}"
        )
    if (
        healing_policy is not None
        and policy.healing_policy is not None
        and healing_policy.policy_id != policy.healing_policy.policy_id
    ):
        raise ValueError(
            "Conflicting BRepHealingPolicy values supplied via CadImportPolicy.healing_policy and healing_policy."
        )
    return healing_policy if healing_policy is not None else policy.healing_policy


def _import(
    resource: CadResource,
    policy: CadImportPolicy,
    /,
    *,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    active_healing = _resolve_iges_healing_policy(policy, healing_policy)
    file = _decode(resource.data)
    factor = length_factor(file.unit_meters, policy.coordinate_contract)
    resolver = _Resolver(file, policy, factor, healing_policy=active_healing)
    by_type: dict[int, list[_Entry]] = {}
    for entry in file.entries.values():
        by_type.setdefault(entry.entity_type, []).append(entry)
    vertex_lists = by_type.get(502, [])
    points = [
        resolver.reals(e, 1 + 3 * k, 3) * factor
        for e in vertex_lists
        for k in range(resolver.count(e, 0))
    ]
    resolver.stage.scale = max(1.0, float(np.max(np.abs(points)))) if points else 1.0
    for entry in by_type.get(186, []):
        resolver.solid(entry)
    resolver.assembly_graph()
    for entry in by_type.get(514, []):
        if entry.number not in resolver.used:
            resolver.shell(entry.number, 1, entry.form == 1, ())
            if entry.form == 1:
                resolver.stage.shells[-1] = (resolver.stage.shells[-1][0], False)
    for entry in by_type.get(510, []):
        if entry.number not in resolver.used:
            resolver.face(entry.number, 1, ())
    for entry in by_type.get(144, []):
        if entry.number not in resolver.used:
            resolver.used.add(entry.number)
            resolver.trimmed_face(entry)
    if not resolver.stage.faces and any(
        entry.entity_type not in _DROPPABLE and entry.entity_type not in (124, 308, 408)
        for entry in file.entries.values()
    ):
        raise refuse(
            "unsupported-entity",
            "file",
            "iges.file.geometry must contain supported B-Rep faces; got nonempty geometry without faces",
        )
    dropped: dict[int, int] = {}
    for entry in file.entries.values():
        if entry.number not in resolver.used:
            if entry.entity_type not in _DROPPABLE and entry.entity_type not in (
                100,
                102,
                104,
                110,
                116,
                123,
                124,
                126,
            ):
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    "iges.file.entity must be consumed or classified as non-geometric; got unconsumed geometry",
                    (entry.name,),
                )
            dropped[entry.entity_type] = dropped.get(entry.entity_type, 0) + 1
    digest = resource.digest
    identity = resource.source_identity("iges")
    resolver.compact_placed_topology()
    healing_evidence: BRepHealingEvidence | None = None
    healing_losses: tuple[AdapterLoss, ...] = ()
    if active_healing is not None:
        model, healing_evidence, healing_losses = heal_cad_stage(
            resolver.stage,
            active_healing,
            coordinate_contract=policy.coordinate_contract,
            source_id=identity,
            source_format=_FORMAT,
            source_digest=digest,
            import_policy_id=policy.policy_id,
            tessellation=policy.tessellation,
            shell_labels=tuple(
                f"shell:{idx}" for idx in range(len(resolver.stage.shells))
            ),
        )
    else:
        model = resolver.stage.publish(
            coordinate_contract=policy.coordinate_contract,
            source_id=identity,
            source_format=_FORMAT,
            source_digest=digest,
            import_policy_id=policy.policy_id,
            tessellation=policy.tessellation,
        )
    stage = resolver.stage
    losses = [
        AdapterLoss(
            f"E{entity_type}",
            "import",
            "dropped",
            f"{count} unreferenced type-{entity_type} entities carry no B-Rep "
            + ("semantics." if entity_type in _DROPPABLE else "boundary (wireframe)."),
            changes_interpretation=False,
        )
        for entity_type, count in sorted(dropped.items())
    ]
    losses.extend(healing_losses)
    losses.extend(cad_import_stage_losses(stage))
    unit_name = _UNITS[file.unit_flag][0]
    resolution_qualifiers: dict[str, str] = {}
    if file.minimum_resolution is not None:
        resolution = _real(file.minimum_resolution, "G19")
        source_text = (
            file.minimum_resolution_raw
            if file.minimum_resolution_raw is not None
            else _string(file.minimum_resolution)
        )
        resolution_qualifiers = {
            "minimum-coordinate-discernibility-source-units": source_text,
            "minimum-coordinate-discernibility-target-units": format(
                resolution * factor, ".17g"
            ),
        }
    waivers = tuple(
        AdapterWaiver(
            loss,
            f"Explicit IGES import under BRepHealingPolicy {active_healing.policy_id} "
            "accepts this audited geometry-healing transformation.",
        )
        for loss in losses
        if loss.changes_interpretation and active_healing is not None
    )
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        _FORMAT,
        "phydrax-brep",
        source_id=identity,
        target_id=model.model_id,
        source_profile=AdapterFormatProfile(
            _FORMAT,
            qualifiers={
                "profile": _SCHEMA,
                "artifact-sha256": digest,
            }
            | resolution_qualifiers,
        ),
        coordinate_mapping=(
            f"IGES unit {unit_name} -> {policy.coordinate_contract.length_unit.symbol} "
            f"(factor {factor!r})",
        ),
        preserved_fields=(
            "exact-carriers",
            "oriented-topology",
            "voids",
            "p-curves",
            "assembly-definitions",
            "assembly-uses",
        ),
        assumptions=(
            "supplied p-curves retained; absent p-curves require an exact algebraic source map or import refuses",
        ),
        losses=losses,
        waivers=waivers,
    )
    verified_gaps = (
        model.geometry.edge_face_gap_bounds
        if model.geometry.edge_face_gap_bounds is not None
        else (0.0,) * len(model.geometry.coedge_edges)
    )
    return CadImportResult(
        model=model,
        format=_FORMAT,
        schema=_SCHEMA,
        source_digest=digest,
        source_length_unit_meters=float(file.unit_meters),
        source_angle_unit_radians=1.0,
        report=report,
        coverage=stage.coverage(dict(resolver.counts)),
        provenance=tuple(stage.provenance)
        + (
            ()
            if resource.source_path is None
            else (("source-path", resource.source_path),)
        ),
        entity_metadata=None,
        tolerance_evidence=build_cad_import_tolerance_evidence(
            model, (), verified_face_gaps=verified_gaps
        ),
        healing_evidence=healing_evidence,
    )


@checked
def decode_iges_resource(
    resource: CadResource,
    policy: CadImportPolicy,
    /,
    *,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one mapped or caller-owned IGES 5.3 resource."""
    try:
        return _import(resource, policy, healing_policy=healing_policy)
    except CadInterchangeError:
        raise
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        np.linalg.LinAlgError,
    ) as error:
        failure = refuse("malformed", "file", str(error), ("file",))
        raise failure from error


@checked
def decode_iges_bytes(
    data: bytes,
    policy: CadImportPolicy,
    /,
    *,
    source_path: str | None = None,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode caller-owned IGES bytes."""
    return decode_cad_bytes(
        data,
        policy,
        decoder=partial(decode_iges_resource, healing_policy=healing_policy),
        source_path=source_path,
    )


@checked
def read_iges(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one descriptor-owned, indexed local IGES file."""
    return read_cad_file(
        path,
        policy,
        decoder=partial(decode_iges_resource, healing_policy=healing_policy),
        trusted_root=trusted_root,
    )


def _require_acyclic_assembly_definitions(
    definition_ids: dict[int, str], links: dict[int, tuple[int, ...]]
) -> None:
    state: dict[int, int] = {}
    for root_number in definition_ids:
        if state.get(root_number, 0) == 2:
            continue
        stack: list[tuple[int, bool]] = [(root_number, False)]
        while stack:
            number, exiting = stack.pop()
            if exiting:
                state[number] = 2
                continue
            current_state = state.get(number, 0)
            if current_state == 2:
                continue
            if current_state == 1:
                raise refuse(
                    "cyclic-reference",
                    f"D{number}",
                    "iges.subfigure.graph must be acyclic; got a repeated definition",
                )
            state[number] = 1
            stack.append((number, True))
            for child in reversed(links[number]):
                child_state = state.get(child, 0)
                if child_state == 1:
                    raise refuse(
                        "cyclic-reference",
                        f"D{child}",
                        "iges.subfigure.graph must be acyclic; got a cyclic reference",
                        (f"D{number}",),
                    )
                if child_state == 0:
                    stack.append((child, False))


def _require_proper_iges_occurrence_orientation(graph: BRepAssemblyGraph) -> None:
    def orientation(placement: BRepAffinePlacement, /) -> int:
        a, b, c = placement.matrix[0][:3]
        d, e, f = placement.matrix[1][:3]
        g, h, i = placement.matrix[2][:3]
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        return 1 if determinant > 0 else -1

    definition_map = {value.definition_id: value for value in graph.definitions}
    orientation_states: dict[str, set[int]] = {}
    pending: list[tuple[str, int, tuple[str, ...]]] = []
    for use in reversed(graph.roots):
        sign = orientation(use.placement)
        if use.solid_index is not None:
            if sign < 0:
                raise refuse(
                    "unsupported-entity",
                    use.use_id,
                    "iges.occurrence.placement must be proper rigid; got a reflection",
                    (use.use_id,),
                )
        elif use.definition_id is not None:
            pending.append((use.definition_id, sign, (use.use_id,)))
    while pending:
        definition_id, outer_sign, chain = pending.pop()
        seen_signs = orientation_states.setdefault(definition_id, set())
        if outer_sign in seen_signs:
            continue
        seen_signs.add(outer_sign)
        for use in reversed(definition_map[definition_id].uses):
            sign = outer_sign * orientation(use.placement)
            if use.solid_index is not None:
                if sign < 0:
                    raise refuse(
                        "unsupported-entity",
                        use.use_id,
                        "iges.occurrence.placement must be proper rigid; got a reflection",
                        (*chain, use.use_id),
                    )
            elif use.definition_id is not None:
                pending.append((use.definition_id, sign, (*chain, use.use_id)))
