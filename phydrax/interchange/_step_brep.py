#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""STEP Part 21 B-Rep topology, assembly, metadata, and public reader entry points."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from typing import Any

import equinox as eqx
import numpy as np

from .._strict import StrictModule
from ..geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from ..geometry.brep._model import BRepModel
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    CircleCurve,
    CylinderPatch,
    EllipseCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)
from ..typing import checked
from ._cad_carriers import RigidPlacement, surface_tag
from ._cad_certification import (
    build_cad_import_tolerance_evidence,
    CadImportToleranceEvidence,
)
from ._cad_curves import curve_parameter, eval_curve_host, transform_pcurve
from ._cad_io import (
    CadResource,
    decode_cad_bytes,
    decompress_step_payload,
    read_cad_file,
)
from ._cad_placement_evidence import certify_placed_model, source_placement_evidence
from ._cad_policy import (
    assembly_use_label,
    CadCodecInvariantError,
    CadImportPolicy,
    CadImportResult,
    CadInterchangeError,
    refuse,
    si_prefix_scale,
    unrepresentable_cad_tolerance_loss,
)
from ._cad_stage import cad_import_stage_losses, CadStage, StagedCoedge
from ._healing import (
    add_cylinder_seam,
    audit_shells,
    BRepHealingDefect,
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    heal_cad_stage,
    repair_record,
    supporting_plane_sense,
)
from ._report import (
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)
from ._step_codec import (
    _ASSEMBLY_ENTITIES,
    _check_graph,
    _Edge,
    _Enum,
    _Instance,
    _instances_named,
    _METADATA_ENTITIES,
    _numbers,
    _parse_step_native,
    _Record,
    _Ref,
    _REPRESENTATIONS,
    _reverse,
    _schema,
    _Typed,
    _Units,
    StepSchema,
)
from ._step_geometry import _StepGeometryDecoder
from ._step_metadata import (
    StepEntityLabels,
    StepEntityMetadata,
    StepMaterialAssignment,
    StepPropertyAssignment,
)
from ._step_writer import _edge_sense_plane_conic


class _Decoder(_StepGeometryDecoder):
    """Map an admitted STEP instance graph to a ``CadStage``."""

    def _check_units(self, instance: _Instance) -> None:
        previous = self.entity_units.setdefault(instance.id, self._scale)
        if previous != self._scale:
            raise self._refuse(
                "units", instance, "Topology is shared by contexts with different units."
            )

    def _vertex(self, reference: Any) -> int:
        instance = self._get(reference)
        if instance.id in self.vertices:
            self._check_units(instance)
            return self.vertices[instance.id]
        self._enter(instance)
        if self._simple(instance).name != "VERTEX_POINT":
            raise self._refuse("unsupported-entity", instance, "Expected VERTEX_POINT.")
        self._check_units(instance)
        index = self._stage().vertex(
            self._point(self._params(instance, 2)[1], 3, True), instance.label
        )
        self._leave()
        self.vertices[instance.id] = index
        return index

    def _pcurve(self, reference: Any) -> tuple[int, AbstractCurve] | None:
        instance = self._get(reference)
        if instance.complex or instance.records[0].name != "PCURVE":
            self._surface(reference)
            return None
        self._enter(instance)
        _, surface, definition = self._params(instance, 3)
        if not isinstance(surface, _Ref):
            raise self._refuse("malformed", instance, "PCURVE requires a basis surface.")
        representation = self._get(definition)
        if self._simple(representation).name != "DEFINITIONAL_REPRESENTATION":
            raise self._refuse(
                "unsupported-entity",
                representation,
                "Expected DEFINITIONAL_REPRESENTATION.",
            )
        items = self._list(self._params(representation, 3)[1], representation)
        if len(items) != 1:
            raise self._refuse(
                "unsupported-entity", representation, "A p-curve must hold one 2D curve."
            )
        self._enter(representation)
        curve = self._curve(items[0], 2)
        self._leave()
        self._leave()
        return surface.id, curve

    def _edge(self, reference: Any) -> _Edge:
        instance = self._get(reference)
        if instance.id in self.edges:
            self._check_units(instance)
            return self.edges[instance.id]
        self._enter(instance)
        if self._simple(instance).name != "EDGE_CURVE":
            raise self._refuse("unsupported-entity", instance, "Expected EDGE_CURVE.")
        self._check_units(instance)
        _, start_, end_, geometry_, same_sense_ = self._params(instance, 5)
        geometry = self._get(geometry_)
        pcurves: list[tuple[int, AbstractCurve]] = []
        name = geometry.records[0].name if not geometry.complex else ""
        if name in ("SURFACE_CURVE", "SEAM_CURVE"):
            self._enter(geometry)
            _, curve_, associated, _ = self._params(geometry, 4)
            curve = self._curve(curve_, 3)
            curve_reference = curve_
            for item in self._list(associated, geometry):
                recovered = self._pcurve(item)
                if recovered is not None:
                    pcurves.append(recovered)
            self._leave()
        elif name == "PCURVE":
            raise self._refuse(
                "unsupported-entity",
                geometry,
                "An edge defined only by a p-curve has no 3D carrier.",
            )
        else:
            curve = self._curve(geometry_, 3)
            curve_reference = geometry_
        start, end = self._vertex(start_), self._vertex(end_)
        same_sense = self._bool(same_sense_, instance)
        trim = (
            self.curve_trims.get(curve_reference.id)
            if isinstance(curve_reference, _Ref)
            else None
        )
        if trim is not None:
            same_sense = same_sense == trim[1]
        stage = self._stage()
        try:
            directed = (start, end) if same_sense else (end, start)
            admitted_tolerance = stage.staging_tolerance
            parameter_range = None
            if trim is not None:
                lower, upper = trim[0]
                endpoints = eval_curve_host(
                    curve, np.asarray((lower, upper), dtype=np.float64)
                )
                vertices = np.asarray(
                    [stage.vertices[index] for index in directed], dtype=np.float64
                )
                gaps = np.linalg.norm(endpoints - vertices, axis=1)
                if np.all(gaps <= admitted_tolerance):
                    parameter_range = (lower, upper)
                else:
                    first, first_gap = curve_parameter(curve, vertices[0])
                    last, last_gap = curve_parameter(curve, vertices[1])
                    if max(first_gap, last_gap) > admitted_tolerance:
                        raise ValueError(
                            f"STEP.edge.vertex_gap must not exceed {admitted_tolerance}; got {max(first_gap, last_gap)}"
                        )
                    period = curve.period
                    if period is not None:
                        first = lower + (first - lower) % period
                        last = lower + (last - lower) % period
                        if last <= first:
                            last += period
                    if gaps[0] <= admitted_tolerance:
                        first = lower
                    if gaps[1] <= admitted_tolerance:
                        last = upper
                    if first < lower or last > upper or last <= first:
                        raise ValueError(
                            f"STEP.edge.range must lie within ({lower}, {upper}); got ({first}, {last})"
                        )
                    parameter_range = (first, last)
            index = stage.edge(
                curve,
                *directed,
                instance.label,
                parameter_range=parameter_range,
            )
            if isinstance(curve, (CircleCurve, EllipseCurve)):
                definition = self._get(curve_reference)
                while self._simple(definition).name == "TRIMMED_CURVE":
                    definition = self._get(self._params(definition, 6)[1])
                previous = self.conic_carriers.get(definition.id)
                if previous is None:
                    self.conic_carriers[definition.id] = stage.edge_curves[index]
                else:
                    if not eqx.tree_equal(stage.curves[previous], curve):
                        raise ValueError(
                            "One STEP conic definition must retain its units and placement."
                        )
                    stage.curves.pop()
                    stage.edge_curves[index] = previous
        except CadInterchangeError:
            raise
        except ValueError as error:
            if self.healing_policy is not None:
                defect = BRepHealingDefect(
                    instance.label,
                    "vertex-gap",
                    float("inf"),
                    self.healing_policy.max_healing_tolerance,
                    str(error),
                )
                raise BRepHealingFailure(
                    str(error),
                    defects=(defect,),
                    entity=instance.label,
                    chain=tuple(self.chain),
                    stage=stage,
                ) from error
            raise self._refuse("inconsistent-geometry", instance, str(error)) from error
        self._leave()
        edge = _Edge(
            index, 1 if same_sense else -1, pcurves, self._parameter_factor(curve)
        )
        self.edges[instance.id] = edge
        return edge

    def _loop(
        self,
        reference: Any,
        surface: int,
        patch: AbstractSurfacePatch,
        factors: tuple[float, float],
    ) -> list[StagedCoedge] | int:
        instance = self._get(reference)
        self._enter(instance)
        record = self._simple(instance)
        if record.name == "VERTEX_LOOP":
            vertex = self._vertex(self._params(instance, 2)[1])
            self._leave()
            return vertex
        if record.name != "EDGE_LOOP":
            raise self._refuse(
                "unsupported-entity",
                instance,
                f"Loop entity {record.name} is not supported.",
            )
        coedges: list[StagedCoedge] = []
        for item in self._list(self._params(instance, 2)[1], instance):
            oriented = self._get(item)
            self._enter(oriented)
            if self._simple(oriented).name != "ORIENTED_EDGE":
                raise self._refuse(
                    "unsupported-entity", oriented, "Expected ORIENTED_EDGE."
                )
            _, _, _, element, orientation_ = self._params(oriented, 5)
            orientation = self._bool(orientation_, oriented)
            edge = self._edge(element)
            candidates = [curve for owner, curve in edge.pcurves if owner == surface]
            chosen = None
            if len(candidates) == 1:
                chosen = candidates[0]
            elif len(candidates) == 2:
                chosen = candidates[0 if orientation else 1]
            pcurve = None
            if chosen is not None:
                try:
                    pcurve = transform_pcurve(chosen, factors, edge.parameter_factor)
                except CadInterchangeError:
                    raise
                except ValueError as error:
                    raise self._refuse(
                        "unsupported-entity",
                        oriented,
                        f"The supplied p-curve parameterization cannot be retained: {error}",
                    ) from error
                if isinstance(patch, PlanePatch):
                    stage = self._stage()
                    pcurve = _edge_sense_plane_conic(
                        pcurve, patch, stage.curves[stage.edge_curves[edge.index]]
                    )
            sense = (1 if orientation else -1) * edge.flip
            coedges.append(
                StagedCoedge(
                    edge.index,
                    sense,
                    pcurve,
                    oriented.label,
                    origin="absent" if pcurve is None else "file",
                )
            )
            self._leave()
        self._leave()
        hp = self.healing_policy
        if not coedges and not (
            hp is not None and (hp.add_missing_seams or hp.normalize_periodic_seams)
        ):
            raise self._refuse("malformed", instance, "An edge loop requires edges.")
        return coedges

    def _repair_face_sense(
        self,
        patch: AbstractSurfacePatch,
        sign: int,
        same_sense: bool,
        instance: _Instance,
    ) -> bool:
        hp = self.healing_policy
        if hp is None or hp.orient_general_shells or not hp.orient_face_senses:
            return same_sense
        if not isinstance(patch, PlanePatch):
            raise self._refuse(
                "unsupported-entity",
                instance,
                "Certified face-sense repair supports only closed convex linear shells.",
            )
        outward = supporting_plane_sense(patch, self.sense_vertices, instance.label)
        corrected = outward * sign > 0
        if corrected != same_sense:
            self.repairs.append(
                repair_record(
                    instance.label,
                    "Oriented face sense by a rational supporting-plane outward test; "
                    "all shell vertices lie on the interior side and at least one strictly so; "
                    "carriers and tolerance unchanged.",
                )
            )
        return corrected

    def _repair_face_seams(
        self,
        patch: AbstractSurfacePatch,
        loops: list[list[StagedCoedge]],
        outer_known: bool,
        instance: _Instance,
    ) -> tuple[list[list[StagedCoedge]], bool]:
        hp = self.healing_policy
        if hp is None or not hp.add_missing_seams or hp.changes_geometry:
            return loops, outer_known
        stage = self._stage()
        if (
            patch.periods[0] is not None
            and len(loops) == 2
            and all(len(loop) == 1 for loop in loops)
        ):
            if not isinstance(patch, CylinderPatch):
                raise self._refuse(
                    "unsupported-entity",
                    instance,
                    "Missing seam between two circular bounds is supported only on a native cylinder.",
                )
            loops = [add_cylinder_seam(stage, patch, loops, instance.label)]
            outer_known = True
            self.repairs.append(
                repair_record(
                    instance.label,
                    "Added a longitudinal periodic seam between two coaxial full-circle bounds; "
                    "paired native-period chart representatives share one unchanged 3D carrier; "
                    "no geometry or tolerance changed.",
                )
            )
        if loops == [[]]:
            if not isinstance(patch, (SpherePatch, TorusPatch)):
                raise self._refuse(
                    "unsupported-entity",
                    instance,
                    "Missing natural seam repair requires a certified sphere or torus periodic chart.",
                )
            loops = [stage.natural_loop(patch, instance.label)]
            outer_known = True
            self.repairs.append(
                repair_record(
                    instance.label,
                    "Added the missing natural periodic seam and its paired chart representatives "
                    "on the source sphere/torus; native symbolic periods prove coincident carriers; "
                    "no geometry or tolerance changed.",
                )
            )
        return loops, outer_known

    def _face(self, reference: Any, sign: int) -> tuple[int, int]:
        instance = self._get(reference)
        if instance.id in self.faces:
            self._check_units(instance)
            index, initial_sign = self.faces[instance.id]
            return index, sign * initial_sign
        self._enter(instance)
        self._check_units(instance)
        record = self._simple(instance)
        if record.name not in ("ADVANCED_FACE", "FACE_SURFACE"):
            raise self._refuse(
                "unsupported-entity",
                instance,
                f"Face entity {record.name} is not supported.",
            )
        face_name, bounds, surface_, same_sense_ = self._params(instance, 4)
        patch, factors = self._surface(surface_)
        if not isinstance(surface_, _Ref):
            raise CadCodecInvariantError(
                f"STEP.face.surface must be an instance reference; got {surface_!r}"
            )
        face_tag = (
            face_name if isinstance(face_name, str) and face_name else surface_tag(patch)
        )
        same_sense = self._bool(same_sense_, instance)
        same_sense = self._repair_face_sense(patch, sign, same_sense, instance)
        outer: list[list[StagedCoedge]] = []
        inner: list[list[StagedCoedge]] = []
        boundary_vertices: list[int] = []
        for item in self._list(bounds, instance):
            bound = self._get(item)
            self._enter(bound)
            name = self._simple(bound).name
            if name not in ("FACE_BOUND", "FACE_OUTER_BOUND"):
                raise self._refuse(
                    "unsupported-entity", bound, f"Bound entity {name} is not supported."
                )
            _, loop_, orientation_ = self._params(bound, 3)
            loop = self._loop(loop_, surface_.id, patch, factors)
            forward = self._bool(orientation_, bound)
            if isinstance(loop, int):
                boundary_vertices.append(loop)
            else:
                loop = loop if forward else _reverse(loop)
                loop = loop if same_sense else _reverse(loop)
                (outer if name == "FACE_OUTER_BOUND" else inner).append(loop)
            self._leave()
        stage = self._stage()
        if len(outer) > 1:
            raise self._refuse(
                "inconsistent-geometry", instance, "A face has several outer bounds."
            )
        loops = outer + inner
        outer_known = bool(outer)
        loops, outer_known = self._repair_face_seams(patch, loops, outer_known, instance)
        if not loops:
            loops = [
                stage.natural_loop(
                    patch,
                    instance.label,
                    boundary_vertices=tuple(boundary_vertices),
                )
            ]
            outer_known = True
        elif boundary_vertices:
            used_vertices = {
                vertex
                for loop in loops
                for coedge in loop
                for vertex in stage.edge_vertices[coedge.edge]
            }
            if any(vertex not in used_vertices for vertex in boundary_vertices):
                raise self._refuse(
                    "unsupported-entity",
                    instance,
                    "A point boundary alongside edge loops lacks source-owned incidence.",
                )
        orientation = (1 if same_sense else -1) * sign
        index = stage.face(
            patch,
            loops,
            orientation,
            face_tag,
            instance.label,
            outer_known=outer_known,
        )
        self._leave()
        self.faces[instance.id] = (index, sign)
        return index, 1

    def _shell(self, reference: Any, sign: int) -> int:
        entered = 0
        seen_shells: set[int] = set()
        current_ref = reference
        try:
            while True:
                instance = self._get(current_ref)
                if instance.id in seen_shells:
                    raise self._refuse(
                        "cyclic-reference",
                        instance,
                        "ORIENTED_CLOSED_SHELL references must be acyclic.",
                    )
                seen_shells.add(instance.id)
                self._enter(instance)
                entered += 1
                record = self._simple(instance)
                if record.name == "ORIENTED_CLOSED_SHELL":
                    _, _, element, orientation = self._params(instance, 4)
                    sign *= 1 if self._bool(orientation, instance) else -1
                    current_ref = element
                    continue
                break
            if record.name not in ("CLOSED_SHELL", "OPEN_SHELL"):
                raise self._refuse(
                    "unsupported-entity",
                    instance,
                    f"Shell entity {record.name} is not supported.",
                )
            hp = self.healing_policy
            if hp is not None and hp.orient_face_senses and not hp.orient_general_shells:
                reachable = {instance.id}
                pending = [instance.id]
                while pending:
                    for child in self.children.get(pending.pop(), ()):
                        if child not in reachable:
                            reachable.add(child)
                            pending.append(child)
                stage = self._stage()
                if record.name != "CLOSED_SHELL" or any(
                    not isinstance(stage.curves[stage.edge_curves[edge.index]], LineCurve)
                    for identifier, edge in self.edges.items()
                    if identifier in reachable
                ):
                    raise self._refuse(
                        "unsupported-entity",
                        instance,
                        "Face-sense repair requires a closed convex shell with linear edges.",
                    )
                self.sense_vertices = tuple(
                    stage.vertices[index]
                    for identifier, index in self.vertices.items()
                    if identifier in reachable
                )
            faces = []
            orientations = []
            for item in self._list(self._params(instance, 2)[1], instance):
                face = self._get(item)
                if not face.complex and face.records[0].name == "ORIENTED_FACE":
                    self._enter(face)
                    _, _, element, orientation = self._params(face, 4)
                    index, incidence = self._face(
                        element, sign * (1 if self._bool(orientation, face) else -1)
                    )
                    self._leave()
                else:
                    index, incidence = self._face(item, sign)
                faces.append(index)
                orientations.append(incidence)
            stage = self._stage()
            stage.shells.append((faces, record.name == "CLOSED_SHELL"))
            stage.shell_orientations[len(stage.shells) - 1] = orientations
            self.shell_labels.append(instance.label)
            return len(stage.shells) - 1
        finally:
            for _ in range(entered):
                self._leave()

    def _prestage(self, root: int) -> None:
        """Stage reachable vertices and edges in authored file order."""
        reachable = {root}
        pending = [root]
        while pending:
            for child in self.children.get(pending.pop(), ()):
                if child not in reachable:
                    reachable.add(child)
                    pending.append(child)
        vertices: list[int] = []
        edges: list[int] = []
        for eid in reachable:
            inst = self.instances[eid]
            if inst.complex:
                continue
            name = inst.records[0].name
            if name == "VERTEX_POINT":
                vertices.append(eid)
            elif name == "EDGE_CURVE":
                edges.append(eid)
        vertices.sort(key=self.entity_order.__getitem__)
        edges.sort(key=self.entity_order.__getitem__)
        for eid in vertices:
            self._vertex(_Ref(eid))
        for eid in edges:
            self._edge(_Ref(eid))

    def _solid(
        self, instance: _Instance, *, sheet_shells: list[int] | None = None
    ) -> int | None:
        """Stage one representation item; returns a solid index (None for shells)."""
        if instance.id in self.solids:
            self._check_units(instance)
            return self.solids[instance.id]
        self._enter(instance)
        self._check_units(instance)
        record = self._simple(instance)
        hp = self.healing_policy
        if (
            hp is not None
            and hp.orient_face_senses
            and record.name == "BREP_WITH_VOIDS"
            and not hp.orient_general_shells
        ):
            raise self._refuse(
                "unsupported-entity",
                instance,
                "Supporting-plane face-sense repair does not support cavity shells.",
            )
        stage = self._stage()
        self._prestage(instance.id)
        match record.name:
            case "MANIFOLD_SOLID_BREP":
                shells = [self._shell(self._params(instance, 2)[1], 1)]
            case "BREP_WITH_VOIDS":
                _, outer, voids = self._params(instance, 3)
                shells = [self._shell(outer, 1)] + [
                    self._shell(item, 1) for item in self._list(voids, instance)
                ]
            case "SHELL_BASED_SURFACE_MODEL":
                staged_sheets = [
                    self._shell(item, 1)
                    for item in self._list(self._params(instance, 2)[1], instance)
                ]
                if sheet_shells is not None:
                    sheet_shells.extend(staged_sheets)
                self._leave()
                return None
            case _:
                raise self._refuse(
                    "unsupported-entity",
                    instance,
                    f"Representation item {record.name} is not supported.",
                )
        stage.solids.append(shells)
        self.solids[instance.id] = len(stage.solids) - 1
        self._leave()
        return self.solids[instance.id]

    def _representation(self, identifier: int) -> list[int]:
        """Stage representation definitions with an explicit dependency stack."""
        if identifier in self.representations:
            return self.representations[identifier]
        direct: dict[int, list[int]] = {}
        active: set[int] = set()
        pending: list[tuple[int, bool]] = [(identifier, False)]
        while pending:
            current, exiting = pending.pop()
            if exiting:
                self.representations[current] = direct[current]
                active.remove(current)
                continue
            if current in self.representations:
                continue
            if current in active:
                raise self._refuse(
                    "cyclic-reference",
                    self.instances[current],
                    "Mapped representation dependencies must be acyclic.",
                )
            instance = self._get(_Ref(current))
            self._enter(instance)
            previous = self.units
            solids: list[int] = []
            sheet_shells: list[int] = []
            mapped_representations: list[int] = []
            try:
                record = next(
                    record
                    for record in instance.records
                    if record.name in _REPRESENTATIONS
                )
                if len(record.params) != 3:
                    raise self._refuse(
                        "malformed",
                        instance,
                        "A representation has name, items and context.",
                    )
                self.units = self._context_units(record.params[2])
                for item in self._list(record.params[1], instance):
                    element = self._get(item)
                    if (
                        not element.complex
                        and element.records[0].name == "AXIS2_PLACEMENT_3D"
                    ):
                        self._frame3(item)
                        continue
                    if element.records[0].name == "MAPPED_ITEM":
                        mapped_rep, placement = self._mapped_item(
                            element, record.params[2]
                        )
                        self.mapped_items.setdefault(current, []).append(
                            (element.id, mapped_rep, placement)
                        )
                        mapped_representations.append(mapped_rep)
                        continue
                    if element.complex:
                        raise self._refuse(
                            "unsupported-entity",
                            element,
                            "Unsupported complex representation item.",
                        )
                    solid = self._solid(element, sheet_shells=sheet_shells)
                    if solid is not None:
                        solids.append(solid)
            finally:
                self.units = previous
                self._leave()
            if sheet_shells:
                self.representation_sheets[current] = sheet_shells
            direct[current] = solids
            active.add(current)
            pending.append((current, True))
            for mapped_rep in reversed(mapped_representations):
                if mapped_rep in active:
                    raise self._refuse(
                        "cyclic-reference",
                        self.instances[mapped_rep],
                        "Mapped representation dependencies must be acyclic.",
                    )
                if mapped_rep not in self.representations:
                    pending.append((mapped_rep, False))
        return self.representations[identifier]

    def _mapped_item(
        self, instance: _Instance, context: Any
    ) -> tuple[int, RigidPlacement]:
        _, source, target = self._params(instance, 3)
        mapping = self._get(source)
        if self._simple(mapping).name != "REPRESENTATION_MAP":
            raise self._refuse(
                "unsupported-entity", mapping, "Expected REPRESENTATION_MAP."
            )
        origin, representation = self._params(mapping, 2)
        mapped = self._get(representation)
        source_placement = self._placement(origin, self._items_context(mapped.id))
        operator = self._get(target)
        if self._simple(operator).name != "CARTESIAN_TRANSFORMATION_OPERATOR_3D":
            raise self._refuse(
                "unsupported-entity",
                operator,
                "Only rigid 3D mapping operators are supported.",
            )
        _, axis1, axis2, location, scale, axis3 = self._params(operator, 6)
        if scale is not None and self._float(scale, operator) != 1.0:
            raise self._refuse(
                "unsupported-entity",
                operator,
                "A mapped occurrence requires exactly unit scale.",
            )
        axis1_vec = (
            np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
            if axis1 is None
            else self._direction(axis1, 3, normalize=False)
        )
        axis2_vec = None if axis2 is None else self._direction(axis2, 3, normalize=False)
        axis3_vec = (
            np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            if axis3 is None
            else self._direction(axis3, 3, normalize=False)
        )
        if axis1 is None and axis3_vec[1] == 0.0 and axis3_vec[2] == 0.0:
            axis1_vec = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        previous = self.units
        self.units = self._context_units(context)
        translation = self._point(location, 3, False)
        translation_scale = self._scale.exact_scale
        self.units = previous
        destination = self._source_frame(
            axis1_vec,
            axis3_vec,
            translation,
            operator.label,
            second_axis=axis2_vec,
            translation_scale=translation_scale,
        )
        return mapped.id, self._compose(
            destination,
            source_placement.inverse(),
            instance.label,
        )


@dataclass(slots=True)
class _Assembly:
    """Product structure: shape representations and placed usages."""

    product_reps: dict[int, list[int]]
    identity_links: dict[int, list[int]]
    children: dict[int, list[tuple[int, int]]]
    placements: dict[int, tuple[int, int, int]]


def _product_structure(
    instances: dict[int, _Instance],
    /,
    *,
    by_type: dict[str, list[_Instance]] | None = None,
) -> _Assembly:
    """Index product definitions, representation links and assembly usages."""
    product_reps: dict[int, list[int]] = {}
    for instance in _instances_named(
        instances, "SHAPE_DEFINITION_REPRESENTATION", by_type=by_type
    ):
        definition, representation = instance.records[0].params[:2]
        if not isinstance(definition, _Ref) or not isinstance(representation, _Ref):
            raise refuse(
                "malformed", instance.label, "Invalid shape definition representation."
            )
        shape = instances[definition.id]
        target = shape.records[0].params[2] if len(shape.records[0].params) == 3 else None
        if (
            isinstance(target, _Ref)
            and "PRODUCT_DEFINITION" in instances[target.id].names
        ):
            product_reps.setdefault(target.id, []).append(representation.id)
    identity_links: dict[int, list[int]] = {}
    placements: dict[int, tuple[int, int, int]] = {}
    transforms: dict[int, tuple[int, int, int]] = {}
    for instance in _instances_named(
        instances, "SHAPE_REPRESENTATION_RELATIONSHIP", by_type=by_type
    ):
        record = (
            instance.record("REPRESENTATION_RELATIONSHIP")
            if instance.complex
            else instance.records[0]
        )
        first, second = record.params[2:4]
        if not isinstance(first, _Ref) or not isinstance(second, _Ref):
            raise refuse(
                "malformed", instance.label, "Invalid representation relationship."
            )
        if "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION" in instance.names:
            operator = instance.record(
                "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"
            ).params[0]
            if not isinstance(operator, _Ref):
                raise refuse(
                    "malformed", instance.label, "Invalid transformation operator."
                )
            transforms[instance.id] = (first.id, second.id, operator.id)
        else:
            identity_links.setdefault(first.id, []).append(second.id)
            identity_links.setdefault(second.id, []).append(first.id)
    for instance in _instances_named(
        instances, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", by_type=by_type
    ):
        relation, shape = instance.records[0].params[:2]
        if (
            not isinstance(relation, _Ref)
            or relation.id not in transforms
            or not isinstance(shape, _Ref)
        ):
            raise refuse(
                "unsupported-entity",
                instance.label,
                "Assembly placement lacks a transformation.",
            )
        usage = instances[shape.id].records[0].params[2]
        if isinstance(usage, _Ref):
            placements[usage.id] = transforms[relation.id]
    children: dict[int, list[tuple[int, int]]] = {}
    for instance in _instances_named(
        instances, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", by_type=by_type
    ):
        params = instance.records[0].params
        if (
            len(params) != 6
            or not isinstance(params[3], _Ref)
            or not isinstance(params[4], _Ref)
        ):
            raise refuse(
                "malformed", instance.label, "Invalid assembly usage occurrence."
            )
        children.setdefault(params[3].id, []).append((instance.id, params[4].id))
    return _Assembly(product_reps, identity_links, children, placements)


def _closure(start: list[int], links: dict[int, list[int]], /) -> list[int]:
    seen = dict.fromkeys(start)
    pending = list(start)
    while pending:
        for linked in links.get(pending.pop(), ()):
            if linked not in seen:
                seen[linked] = None
                pending.append(linked)
    return list(seen)


def _assembly_affine(placement: RigidPlacement, /) -> BRepAffinePlacement:
    rows = tuple(
        tuple(Fraction(float(value)) for value in row) for row in placement.matrix()
    ) + ((Fraction(0), Fraction(0), Fraction(0), Fraction(1)),)
    return BRepAffinePlacement(rows)


def _product_representations(
    decoder: _Decoder, assembly: _Assembly, product: int, /
) -> tuple[int, ...]:
    return tuple(
        identifier
        for identifier in _closure(
            assembly.product_reps.get(product, []), assembly.identity_links
        )
        if decoder.instances[identifier].names & _REPRESENTATIONS
    )


def _product_usage_placement(
    decoder: _Decoder,
    assembly: _Assembly,
    usage: int,
    child_representations: tuple[int, ...],
    /,
) -> RigidPlacement:
    label = decoder.instances[usage].label
    if usage not in assembly.placements:
        raise refuse("unsupported-entity", label, "Assembly usage has no placement.")
    first, second, operator = assembly.placements[usage]
    child, parent = (first, second) if first in child_representations else (second, first)
    if child not in child_representations:
        raise refuse(
            "inconsistent-geometry",
            label,
            "Placement does not relate the used component.",
        )
    transform = decoder._get(_Ref(operator))
    if decoder._simple(transform).name != "ITEM_DEFINED_TRANSFORMATION":
        raise decoder._refuse(
            "unsupported-entity", transform, "Expected ITEM_DEFINED_TRANSFORMATION."
        )
    _, _, source, target = decoder._params(transform, 4)
    if child != first:
        source, target = target, source
    decoder._enter(transform)
    origin = decoder._placement(source, decoder._items_context(child))
    destination = decoder._placement(target, decoder._items_context(parent))
    decoder._leave()
    if origin.is_identity:
        return destination
    return decoder._compose(destination, origin.inverse(), transform.label)


def _step_assembly_graph(
    decoder: _Decoder,
    assembly: _Assembly,
    representations: Sequence[_Instance],
    /,
) -> tuple[BRepAssemblyGraph, tuple[tuple[str, str], ...]]:
    """Build native definitions and uses from STEP entity references."""
    product_roots, product_order, product_representations, representation_order = (
        _order_step_assembly_inputs(decoder, assembly, representations)
    )
    representation_ids = {
        identifier: f"step-representation-#{identifier}"
        for identifier in representation_order
    }
    product_definition_ids = {
        product: f"step-product-definition-#{product}" for product in product_order
    }
    definitions: list[BRepAssemblyDefinition] = []
    provenance: list[tuple[str, str]] = []
    identity = BRepAffinePlacement.identity()
    for representation in representation_order:
        uses: list[BRepAssemblyUse] = []
        for solid_position, solid in enumerate(
            decoder.representations.get(representation, ())
        ):
            use_id = f"step-representation-use-#{representation}-solid-{solid_position}"
            uses.append(BRepAssemblyUse(use_id, identity, solid_index=solid))
            provenance.append(
                (
                    assembly_use_label(representation_ids[representation], use_id),
                    f"representation:#{representation}",
                )
            )
        for item_position, (item, mapped, placement) in enumerate(
            decoder.mapped_items.get(representation, ())
        ):
            use_id = f"step-representation-use-#{representation}-mapped-{item_position}-#{item}"
            uses.append(
                BRepAssemblyUse(
                    use_id,
                    _assembly_affine(placement),
                    definition_id=representation_ids[mapped],
                    placement_evidence=source_placement_evidence(placement),
                )
            )
            provenance.append(
                (
                    assembly_use_label(representation_ids[representation], use_id),
                    f"mapped-item:#{item}",
                )
            )
        definition_id = representation_ids[representation]
        definitions.append(BRepAssemblyDefinition(definition_id, tuple(uses)))
        provenance.append(
            (
                f"assembly-definition:{definition_id}",
                decoder.instances[representation].label,
            )
        )
    for product in product_order:
        uses = []
        reps = product_representations[product]
        if len(reps) != len(set(reps)):
            raise refuse(
                "malformed",
                decoder.instances[product].label,
                "STEP product definition must not repeat one shape representation reference.",
            )
        for representation in reps:
            use_id = f"step-product-use-#{product}-representation-#{representation}"
            uses.append(
                BRepAssemblyUse(
                    use_id,
                    identity,
                    definition_id=representation_ids[representation],
                )
            )
            provenance.append(
                (
                    assembly_use_label(product_definition_ids[product], use_id),
                    f"product-representation:#{representation}",
                )
            )
        for usage, child in assembly.children.get(product, ()):
            child_representations = product_representations[child]
            placement = _product_usage_placement(
                decoder, assembly, usage, child_representations
            )
            use_id = f"step-use-#{usage}"
            uses.append(
                BRepAssemblyUse(
                    use_id,
                    _assembly_affine(placement),
                    definition_id=product_definition_ids[child],
                    placement_evidence=source_placement_evidence(placement),
                )
            )
            provenance.append(
                (
                    assembly_use_label(product_definition_ids[product], use_id),
                    decoder.instances[usage].label,
                )
            )
        definition_id = product_definition_ids[product]
        definitions.append(BRepAssemblyDefinition(definition_id, tuple(uses)))
        provenance.append(
            (f"assembly-definition:{definition_id}", decoder.instances[product].label)
        )
    root_uses: list[BRepAssemblyUse] = []
    for product in product_roots:
        use_id = f"step-root-product-#{product}"
        root_uses.append(
            BRepAssemblyUse(
                use_id, identity, definition_id=product_definition_ids[product]
            )
        )
        provenance.append(
            (assembly_use_label(None, use_id), decoder.instances[product].label)
        )
    represented = {
        representation
        for product in product_order
        for representation in product_representations[product]
    }
    represented.update(
        mapped for items in decoder.mapped_items.values() for _, mapped, _ in items
    )
    for representation in representation_order:
        if representation in represented:
            continue
        use_id = f"step-root-representation-#{representation}"
        root_uses.append(
            BRepAssemblyUse(
                use_id, identity, definition_id=representation_ids[representation]
            )
        )
        provenance.append(
            (assembly_use_label(None, use_id), decoder.instances[representation].label)
        )
    graph = BRepAssemblyGraph(
        tuple(root_uses), tuple(definitions), len(decoder._stage().solids)
    )
    if decoder.representation_sheets:
        _require_single_unplaced_step_sheets(decoder, graph, representation_ids, identity)
    return graph, tuple(provenance)


def _order_step_assembly_inputs(
    decoder: _Decoder,
    assembly: _Assembly,
    representations: Sequence[_Instance],
) -> tuple[tuple[int, ...], list[int], dict[int, tuple[int, ...]], list[int]]:
    products = set(assembly.product_reps) | set(assembly.children)
    products.update(child for usages in assembly.children.values() for _, child in usages)
    related = {child for usages in assembly.children.values() for _, child in usages}
    product_source_order = tuple(
        product for product in decoder.instances if product in products
    )
    product_roots = tuple(
        product for product in product_source_order if product not in related
    )
    product_order: list[int] = []
    seen_products: set[int] = set()
    pending_products = list(reversed(product_roots))
    while pending_products:
        product = pending_products.pop()
        if product in seen_products:
            continue
        seen_products.add(product)
        product_order.append(product)
        pending_products.extend(
            child for _, child in reversed(assembly.children.get(product, ()))
        )
    for product in product_source_order:
        if product not in seen_products:
            seen_products.add(product)
            product_order.append(product)
    product_representations = {
        product: _product_representations(decoder, assembly, product)
        for product in product_order
    }
    representation_order: list[int] = []
    seen_representations: set[int] = set()
    for product in product_order:
        for representation in product_representations[product]:
            if representation not in seen_representations:
                seen_representations.add(representation)
                representation_order.append(representation)
    for instance in representations:
        if instance.id not in seen_representations:
            seen_representations.add(instance.id)
            representation_order.append(instance.id)
    for items in decoder.mapped_items.values():
        for _, mapped, _ in items:
            if mapped not in seen_representations:
                seen_representations.add(mapped)
                representation_order.append(mapped)
                decoder._representation(mapped)
    return product_roots, product_order, product_representations, representation_order


def _require_single_unplaced_step_sheets(
    decoder: _Decoder,
    graph: BRepAssemblyGraph,
    representation_ids: dict[int, str],
    identity: BRepAffinePlacement,
) -> None:
    defs_by_id = {d.definition_id: d for d in graph.definitions}
    rep_id_to_num = {
        definition_id: rep_num
        for rep_num, definition_id in representation_ids.items()
        if rep_num in decoder.representation_sheets
    }
    sheet_placements: dict[int, list[BRepAffinePlacement]] = {
        rep_num: [] for rep_num in decoder.representation_sheets
    }
    walk_stack: list[tuple[str, BRepAffinePlacement]] = [
        (use.definition_id, use.placement)
        for use in reversed(graph.roots)
        if use.definition_id is not None
    ]
    while walk_stack:
        def_id, current_pose = walk_stack.pop()
        if def_id in rep_id_to_num:
            sheet_placements[rep_id_to_num[def_id]].append(current_pose)
        definition = defs_by_id.get(def_id)
        if definition is None:
            continue
        for use in reversed(definition.uses):
            if use.definition_id is not None:
                walk_stack.append(
                    (use.definition_id, current_pose.compose(use.placement))
                )
    for rep_num, poses in sorted(sheet_placements.items()):
        if len(poses) != 1 or poses[0] != identity:
            raise refuse(
                "unsupported-entity",
                decoder.instances[rep_num].label,
                "STEP placed or repeated SHELL_BASED_SURFACE_MODEL occurrences cannot be represented as solid assembly leaves.",
            )


class _DecodedStep(StrictModule):
    model: BRepModel
    schema: StepSchema = eqx.field(static=True)
    units: _Units = eqx.field(static=True)
    representation_units: tuple[tuple[str, _Units], ...] = eqx.field(static=True)
    decoder: _Decoder = eqx.field(static=True)
    healing_evidence: BRepHealingEvidence | None = eqx.field(static=True, default=None)
    compressed: bool = eqx.field(static=True, default=False)


def _resolve_step_healing_policy(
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


def _decode(
    resource: CadResource,
    policy: CadImportPolicy,
    /,
    *,
    healing_policy: BRepHealingPolicy | None = None,
) -> _DecodedStep:
    payload, compressed = decompress_step_payload(resource.data)
    parsed = _parse_step_native(payload)
    header = parsed.header
    instances = parsed.instances
    children = parsed.children
    by_type = parsed.by_type
    schema = _schema(header)
    active_healing = _resolve_step_healing_policy(policy, healing_policy)
    decoder = _Decoder(
        instances,
        policy,
        healing_policy=active_healing,
        by_type=by_type,
        entity_order=parsed.entity_order,
    )
    decoder.children = children
    for uncertainty in _instances_named(
        instances, "UNCERTAINTY_MEASURE_WITH_UNIT", by_type=by_type
    ):
        decoder._record_uncertainty(_Ref(uncertainty.id))
    assembly = _product_structure(instances, by_type=by_type)
    products = set(assembly.product_reps) | set(assembly.children)
    products.update(child for usages in assembly.children.values() for _, child in usages)
    _check_graph(
        {
            product: _Instance(
                product,
                (
                    _Record(
                        "PRODUCT_DEFINITION",
                        tuple(
                            _Ref(child) for _, child in assembly.children.get(product, ())
                        ),
                    ),
                ),
                False,
            )
            for product in products
        },
    )
    rep_ids: set[int] = set()
    representations: list[_Instance] = []
    for rep_kind in _REPRESENTATIONS:
        for instance in by_type.get(rep_kind, ()):
            if instance.id not in rep_ids:
                rep_ids.add(instance.id)
                representations.append(instance)
    representations.sort(key=lambda inst: parsed.entity_order[inst.id])
    factors = [
        decoder._context_units(decoder._items_context(instance.id)).scale
        for instance in representations
    ]
    if not factors:
        raise refuse(
            "unsupported-entity", "DATA", "The file contains no shape representation."
        )
    extent = max(
        (
            abs(value)
            for instance in _instances_named(
                instances, "CARTESIAN_POINT", by_type=by_type
            )
            if not instance.complex and len(instance.records[0].params) == 2
            for value in _numbers(instance.records[0].params[1])
        ),
        default=1.0,
    )
    stage = CadStage(
        max(1.0, extent * max(factors)),
        policy.pcurve_fit,
        relative_geometric_tolerance=policy.relative_geometric_tolerance,
        healing_tolerance=(
            0.0 if active_healing is None else active_healing.max_healing_tolerance
        ),
    )
    decoder.stage = stage
    for representation in representations:
        decoder._representation(representation.id)
    assembly_graph, assembly_provenance = _step_assembly_graph(
        decoder, assembly, representations
    )
    stage.assembly_graph = assembly_graph
    stage.provenance.extend(assembly_provenance)
    if not stage.faces and (
        stage.shells
        or stage.solids
        or not any(
            "SHAPE_REPRESENTATION" in instance.names for instance in representations
        )
        or any(
            name.startswith(("TESSELLATED_", "TRIANGULATED_", "COMPLEX_TRIANGULATED_"))
            or name == "CARTESIAN_POINT_LIST_3D"
            for name in by_type
        )
    ):
        raise refuse(
            "unsupported-entity",
            "DATA",
            "The file contains no admitted B-Rep or empty shape.",
        )
    representation_units = tuple(
        (
            f"#{instance.id}",
            decoder._context_units(decoder._items_context(instance.id)),
        )
        for instance in sorted(representations, key=lambda item: item.id)
    )
    units = representation_units[0][1]
    digest = resource.digest
    identity = resource.source_identity("step")
    healing_evidence: BRepHealingEvidence | None = None
    try:
        if active_healing is not None:
            model, healing_evidence, healing_losses = heal_cad_stage(
                stage,
                active_healing,
                coordinate_contract=policy.coordinate_contract,
                source_id=identity,
                source_format="step",
                source_digest=digest,
                import_policy_id=policy.policy_id,
                tessellation=(
                    None
                    if policy.maximum_placement_deviation > 0.0
                    else policy.tessellation
                ),
                shell_labels=tuple(decoder.shell_labels),
            )
            decoder.repairs.extend(healing_losses)
        else:
            model = stage.publish(
                coordinate_contract=policy.coordinate_contract,
                source_id=identity,
                source_format="step",
                source_digest=digest,
                import_policy_id=policy.policy_id,
                tessellation=(
                    None
                    if policy.maximum_placement_deviation > 0.0
                    else policy.tessellation
                ),
            )
            model, repairs, decoder.orientation_assumptions = audit_shells(
                model, BRepHealingPolicy(), tuple(decoder.shell_labels)
            )
            decoder.repairs.extend(repairs)
        if policy.maximum_placement_deviation > 0.0:
            model = certify_placed_model(model, policy)
    except CadInterchangeError:
        raise
    except ValueError as error:
        raise refuse("inconsistent-geometry", "DATA", str(error)) from error
    return _DecodedStep(
        model=model,
        schema=schema,
        units=units,
        representation_units=representation_units,
        decoder=decoder,
        healing_evidence=healing_evidence,
        compressed=compressed,
    )


# --------------------------------------------------------------- metadata


_PRESENTATION_CHILDREN = {
    "PRESENTATION_STYLE_ASSIGNMENT": (1, 0, "SURFACE_STYLE_USAGE"),
    "SURFACE_STYLE_USAGE": (2, 1, "SURFACE_SIDE_STYLE"),
    "SURFACE_SIDE_STYLE": (2, 1, "SURFACE_STYLE_FILL_AREA"),
    "SURFACE_STYLE_FILL_AREA": (1, 0, "FILL_AREA_STYLE"),
    "FILL_AREA_STYLE": (2, 1, "FILL_AREA_STYLE_COLOUR"),
    "FILL_AREA_STYLE_COLOUR": (2, 1, "COLOUR_RGB"),
}

type _Colors = tuple[tuple[float, float, float], ...]


def _presentation_colors(
    decoder: _Decoder,
    reference: Any,
    expected: str,
    decoded: dict[int, _Colors | None],
    /,
) -> _Colors | None:
    if not isinstance(reference, _Ref):
        return None
    instance = decoder.instances[reference.id]
    if instance.complex or instance.records[0].name != expected:
        return None
    if instance.id in decoded:
        return decoded[instance.id]
    record = instance.records[0]
    colors: _Colors | None = None
    if record.name == "COLOUR_RGB":
        colors = _rgb_color(record.params)
    elif record.name == "SURFACE_STYLE_USAGE":
        if len(record.params) == 2 and isinstance(record.params[0], _Enum):
            side_name = record.params[0].value
            if side_name == "BOTH":
                colors = _presentation_colors(
                    decoder, record.params[1], "SURFACE_SIDE_STYLE", decoded
                )
            elif side_name in ("POSITIVE", "NEGATIVE"):
                label = f"{instance.label} (.{side_name}.)"
                if label not in decoder.unsupported_style_sides:
                    decoder.unsupported_style_sides.append(label)
    else:
        count, index, child_name = _PRESENTATION_CHILDREN[record.name]
        if len(record.params) == count:
            children = record.params[index]
            references = children if isinstance(children, tuple) else (children,)
            found: set[tuple[float, float, float]] = set()
            for child in references:
                child_colors = _presentation_colors(decoder, child, child_name, decoded)
                if child_colors is None:
                    break
                found.update(child_colors)
            else:
                colors = tuple(sorted(found))
    if colors is not None:
        decoder.seen.add(instance.id)
    decoded[instance.id] = colors
    return colors


def _rgb_color(
    params: tuple[Any, ...], /
) -> tuple[tuple[float, float, float], ...] | None:
    if len(params) != 4:
        return None
    values = params[1:]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        return None
    color = tuple(float(v) for v in values)
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in color):
        return None
    return ((color[0], color[1], color[2]),)


def _metadata_names(decoder: _Decoder, names: dict[int, list[str]], /) -> None:
    for key in names:
        record = decoder.instances[key].records[0]
        if record.params and isinstance(record.params[0], str) and record.params[0]:
            names[key].append(record.params[0])
    for instance in _instances_named(
        decoder.instances, "NAME_ATTRIBUTE", by_type=decoder.by_type
    ):
        params = instance.records[0].params
        if (
            len(params) == 2
            and isinstance(params[0], str)
            and params[0]
            and isinstance(params[1], _Ref)
            and params[1].id in names
        ):
            names[params[1].id].append(params[0])
            decoder.seen.add(instance.id)


def _metadata_product_label(decoder: _Decoder, definition: int, /) -> str | None:
    product_definition = decoder.instances[definition].records[0]
    if len(product_definition.params) != 4:
        return None
    formation_ref = product_definition.params[2]
    if not isinstance(formation_ref, _Ref):
        return None
    formation = decoder.instances[formation_ref.id].records[0]
    expected_fields = {
        "PRODUCT_DEFINITION_FORMATION": 3,
        "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE": 4,
    }.get(formation.name)
    if len(formation.params) != expected_fields:
        return None
    product_ref = formation.params[2]
    if not isinstance(product_ref, _Ref):
        return None
    product = decoder.instances[product_ref.id].records[0]
    if (
        product.name != "PRODUCT"
        or len(product.params) != 4
        or not isinstance(product.params[1], str)
    ):
        return None
    decoder.seen.update((definition, formation_ref.id, product_ref.id))
    return product.params[1]


def _metadata_product_names(decoder: _Decoder, names: dict[int, list[str]], /) -> None:
    assembly = _product_structure(decoder.instances, by_type=decoder.by_type)
    for definition, representations in assembly.product_reps.items():
        name = _metadata_product_label(decoder, definition)
        if name is None:
            continue
        for representation in representations:
            solids = decoder.representations.get(representation, [])
            for key, index in decoder.solids.items():
                if index in solids and name and key in names:
                    names[key].append(name)


def _metadata_colors(
    decoder: _Decoder, colors: dict[int, list[tuple[float, float, float]]], /
) -> None:
    decoded: dict[int, _Colors | None] = {}
    for instance in _instances_named(
        decoder.instances, "STYLED_ITEM", by_type=decoder.by_type
    ):
        params = instance.records[0].params
        if (
            len(params) != 3
            or not isinstance(params[2], _Ref)
            or params[2].id not in colors
        ):
            continue
        if not isinstance(params[1], tuple):
            continue
        found = [
            _presentation_colors(decoder, style, "PRESENTATION_STYLE_ASSIGNMENT", decoded)
            for style in params[1]
        ]
        if any(value is None for value in found):
            continue
        for value in found:
            if value is not None:
                colors[params[2].id].extend(value)
        decoder.seen.add(instance.id)


def _metadata_layers(decoder: _Decoder, layers: dict[int, list[str]], /) -> None:
    for instance in _instances_named(
        decoder.instances, "PRESENTATION_LAYER_ASSIGNMENT", by_type=decoder.by_type
    ):
        params = instance.records[0].params
        if (
            len(params) != 3
            or not isinstance(params[0], str)
            or not params[0]
            or not isinstance(params[2], tuple)
        ):
            continue
        for reference in params[2]:
            if isinstance(reference, _Ref) and reference.id in layers:
                layers[reference.id].append(params[0])
        decoder.seen.add(instance.id)


_SI_UNIT_BASE: dict[str, tuple[float, str, str]] = {
    "METRE": (1.0, "m", "length"),
    "GRAM": (1.0e-3, "g", "mass"),
    "SECOND": (1.0, "s", "time"),
    "KELVIN": (1.0, "K", "temperature"),
    "PASCAL": (1.0, "Pa", "pressure"),
    "NEWTON": (1.0, "N", "force"),
    "JOULE": (1.0, "J", "energy"),
    "WATT": (1.0, "W", "power"),
    "RADIAN": (1.0, "rad", "angle"),
    "STERADIAN": (1.0, "sr", "solid_angle"),
    "HERTZ": (1.0, "Hz", "frequency"),
    "AMPERE": (1.0, "A", "current"),
    "VOLT": (1.0, "V", "voltage"),
    "OHM": (1.0, "Ohm", "resistance"),
    "DEGREE_CELSIUS": (1.0, "degC", "temperature"),
}

_SI_PREFIX_SYMBOL: dict[str, str] = {
    "EXA": "E",
    "PETA": "P",
    "TERA": "T",
    "GIGA": "G",
    "MEGA": "M",
    "KILO": "k",
    "HECTO": "h",
    "DECA": "da",
    "DECI": "d",
    "CENTI": "c",
    "MILLI": "m",
    "MICRO": "u",
    "NANO": "n",
    "PICO": "p",
    "FEMTO": "f",
    "ATTO": "a",
}


@dataclass(frozen=True, slots=True)
class _ParsedPropertyItem:
    name: str
    value: float | str
    unit_symbol: str | None
    is_density: bool
    density_si: float | None


def _is_density_dimensions(dims: dict[str, float], /) -> bool:
    if not dims:
        return False
    mass_ok = abs(dims.get("mass", 0.0) - 1.0) <= 1.0e-9
    length_ok = abs(dims.get("length", 0.0) + 3.0) <= 1.0e-9
    others_zero = all(
        abs(exp) <= 1.0e-9 for key, exp in dims.items() if key not in ("mass", "length")
    )
    return mass_ok and length_ok and others_zero


def _format_derived_unit_symbol(parts: list[tuple[str, float]], /) -> str | None:
    if not parts:
        return None
    numer: list[str] = []
    denom: list[str] = []
    for sym, exp in parts:
        if not sym or exp == 0.0:
            continue
        abs_exp = abs(exp)
        exp_text = (
            ""
            if abs_exp == 1.0
            else f"^{int(abs_exp) if abs_exp.is_integer() else abs_exp:g}"
        )
        term = f"{sym}{exp_text}"
        (numer if exp > 0.0 else denom).append(term)
    if not numer and not denom:
        return None
    top = "*".join(numer) if numer else "1"
    if not denom:
        return top
    bottom = "*".join(denom)
    return f"{top}/{bottom}"


def _decode_si_property_unit(
    instance: _Instance, /
) -> tuple[float, str | None, dict[str, float]]:
    params = instance.record("SI_UNIT").params
    if len(params) != 2 or not isinstance(params[1], _Enum):
        return 1.0, None, {}
    base = _SI_UNIT_BASE.get(params[1].value)
    if base is None:
        return 1.0, None, {}
    base_scale, base_sym, dim_tag = base
    prefix = params[0].value if isinstance(params[0], _Enum) else None
    try:
        prefix_scale = float(si_prefix_scale(prefix))
    except ValueError:
        return 1.0, base_sym, {dim_tag: 1.0}
    prefix_sym = "" if prefix is None else _SI_PREFIX_SYMBOL.get(prefix, "")
    return prefix_scale * base_scale, f"{prefix_sym}{base_sym}", {dim_tag: 1.0}


def _decode_conversion_property_unit(
    decoder: _Decoder, instance: _Instance, visited: set[int], /
) -> tuple[float, str | None, dict[str, float]]:
    params = instance.record("CONVERSION_BASED_UNIT").params
    label = params[0] if len(params) >= 1 and isinstance(params[0], str) else ""
    if (
        len(params) < 2
        or not isinstance(params[1], _Ref)
        or params[1].id not in decoder.instances
    ):
        return 1.0, (label or None), {}
    factor_inst = decoder.instances[params[1].id]
    decoder.seen.add(factor_inst.id)
    rec = (
        factor_inst.record("MEASURE_WITH_UNIT")
        if factor_inst.complex and "MEASURE_WITH_UNIT" in factor_inst.names
        else factor_inst.records[0]
    )
    if len(rec.params) < 2:
        return 1.0, (label or None), {}
    raw_mag = rec.params[0].value if isinstance(rec.params[0], _Typed) else rec.params[0]
    if (
        isinstance(raw_mag, bool)
        or not isinstance(raw_mag, (int, float))
        or not np.isfinite(raw_mag)
    ):
        return 1.0, (label or None), {}
    base_scale, base_sym, base_dims = _decode_property_unit(
        decoder, rec.params[1], seen_ids=visited
    )
    return float(raw_mag) * base_scale, (label or base_sym), base_dims


def _decode_derived_property_unit(
    decoder: _Decoder, instance: _Instance, visited: set[int], /
) -> tuple[float, str | None, dict[str, float]]:
    params = instance.record("DERIVED_UNIT").params
    if len(params) != 1 or not isinstance(params[0], tuple):
        return 1.0, None, {}
    scale = 1.0
    dims: dict[str, float] = {}
    sym_parts: list[tuple[str, float]] = []
    for elem_ref in params[0]:
        if not isinstance(elem_ref, _Ref) or elem_ref.id not in decoder.instances:
            continue
        elem = decoder.instances[elem_ref.id]
        if elem.complex or elem.records[0].name != "DERIVED_UNIT_ELEMENT":
            continue
        decoder.seen.add(elem.id)
        eparams = elem.records[0].params
        if (
            len(eparams) != 2
            or isinstance(eparams[1], bool)
            or not isinstance(eparams[1], (int, float))
        ):
            continue
        exp = float(eparams[1])
        u_scale, u_sym, u_dims = _decode_property_unit(
            decoder, eparams[0], seen_ids=visited
        )
        scale *= u_scale**exp
        for key, val in u_dims.items():
            dims[key] = dims.get(key, 0.0) + val * exp
        if u_sym:
            sym_parts.append((u_sym, exp))
    return scale, _format_derived_unit_symbol(sym_parts), dims


def _decode_property_unit(
    decoder: _Decoder,
    reference: Any,
    /,
    *,
    seen_ids: set[int] | None = None,
) -> tuple[float, str | None, dict[str, float]]:
    if not isinstance(reference, _Ref) or reference.id not in decoder.instances:
        return 1.0, None, {}
    visited = set() if seen_ids is None else seen_ids
    if reference.id in visited:
        return 1.0, None, {}
    visited.add(reference.id)
    instance = decoder.instances[reference.id]
    names = instance.names
    decoder.seen.add(instance.id)
    if "SI_UNIT" in names:
        return _decode_si_property_unit(instance)
    if "CONVERSION_BASED_UNIT" in names:
        return _decode_conversion_property_unit(decoder, instance, visited)
    if "DERIVED_UNIT" in names:
        return _decode_derived_property_unit(decoder, instance, visited)
    if "CONTEXT_DEPENDENT_UNIT" in names:
        params = instance.record("CONTEXT_DEPENDENT_UNIT").params
        if len(params) >= 2 and isinstance(params[1], str):
            return 1.0, (params[1].strip() or None), {}
    return 1.0, None, {}


def _extract_measure_item(
    decoder: _Decoder, instance: _Instance, /
) -> _ParsedPropertyItem | None:
    if not instance.complex and instance.records[0].name == "MEASURE_REPRESENTATION_ITEM":
        params = instance.records[0].params
        if len(params) != 3 or not isinstance(params[0], str):
            return None
        item_name, raw_val, unit_ref = params
    elif (
        instance.complex
        and "MEASURE_REPRESENTATION_ITEM" in instance.names
        and "MEASURE_WITH_UNIT" in instance.names
        and "REPRESENTATION_ITEM" in instance.names
    ):
        rep_params = instance.record("REPRESENTATION_ITEM").params
        mw_params = instance.record("MEASURE_WITH_UNIT").params
        if (
            len(rep_params) < 1
            or not isinstance(rep_params[0], str)
            or len(mw_params) < 2
        ):
            return None
        item_name = rep_params[0]
        raw_val, unit_ref = mw_params[0], mw_params[1]
    else:
        return None
    measure_kind = raw_val.name if isinstance(raw_val, _Typed) else ""
    scalar = raw_val.value if isinstance(raw_val, _Typed) else raw_val
    if (
        isinstance(scalar, bool)
        or not isinstance(scalar, (int, float))
        or not np.isfinite(scalar)
    ):
        return None
    numeric = float(scalar)
    unit_scale, unit_symbol, dims = _decode_property_unit(decoder, unit_ref)
    decoder.seen.add(instance.id)
    is_density = (
        measure_kind == "MASS_DENSITY_MEASURE"
        or _is_density_dimensions(dims)
        or item_name.strip().lower() in ("density", "mass density", "mass_density")
    )
    density_si = (
        numeric * unit_scale
        if is_density and np.isfinite(numeric * unit_scale) and numeric * unit_scale > 0.0
        else None
    )
    return _ParsedPropertyItem(
        name=item_name.strip(),
        value=numeric,
        unit_symbol=unit_symbol,
        is_density=is_density,
        density_si=density_si,
    )


def _extract_representation_items(
    decoder: _Decoder, rep_ref: Any, /
) -> list[_ParsedPropertyItem]:
    if not isinstance(rep_ref, _Ref) or rep_ref.id not in decoder.instances:
        return []
    rep = decoder.instances[rep_ref.id]
    if "REPRESENTATION" not in rep.names:
        return []
    record = rep.record("REPRESENTATION")
    if len(record.params) != 3 or not isinstance(record.params[1], tuple):
        return []
    decoder.seen.add(rep.id)
    parsed: list[_ParsedPropertyItem] = []
    for item_ref in record.params[1]:
        if not isinstance(item_ref, _Ref) or item_ref.id not in decoder.instances:
            continue
        item = decoder.instances[item_ref.id]
        measure = _extract_measure_item(decoder, item)
        if measure is not None:
            parsed.append(measure)
            continue
        if not item.complex and item.records[0].name == "DESCRIPTIVE_REPRESENTATION_ITEM":
            params = item.records[0].params
            if (
                len(params) == 2
                and isinstance(params[0], str)
                and isinstance(params[1], str)
            ):
                decoder.seen.add(item.id)
                parsed.append(
                    _ParsedPropertyItem(
                        name=params[0].strip(),
                        value=params[1],
                        unit_symbol=None,
                        is_density=False,
                        density_si=None,
                    )
                )
        elif not item.complex and item.records[0].name == "VALUE_REPRESENTATION_ITEM":
            params = item.records[0].params
            if len(params) == 2 and isinstance(params[0], str):
                raw_val = params[1].value if isinstance(params[1], _Typed) else params[1]
                if (
                    not isinstance(raw_val, bool)
                    and isinstance(raw_val, (int, float))
                    and np.isfinite(raw_val)
                ):
                    decoder.seen.add(item.id)
                    parsed.append(
                        _ParsedPropertyItem(
                            name=params[0].strip(),
                            value=float(raw_val),
                            unit_symbol=None,
                            is_density=False,
                            density_si=None,
                        )
                    )
    return parsed


def _product_target_keys(
    decoder: _Decoder, targets: dict[int, Any], /
) -> dict[int, list[int]]:
    assembly = _product_structure(decoder.instances, by_type=decoder.by_type)
    solid_to_key = {index: key for key, index in decoder.solids.items() if key in targets}
    mapping: dict[int, list[int]] = {}
    for product_id, reps in assembly.product_reps.items():
        keys: list[int] = []
        for rep_id in _closure(reps, assembly.identity_links):
            for solid_idx in decoder.representations.get(rep_id, ()):
                key = solid_to_key.get(solid_idx)
                if key is not None and key not in keys:
                    keys.append(key)
        if keys:
            mapping[product_id] = keys
    return mapping


def _resolve_characterized_keys(
    decoder: _Decoder,
    reference: Any,
    targets: dict[int, Any],
    product_targets: dict[int, list[int]],
    /,
) -> list[int]:
    if not isinstance(reference, _Ref):
        return []
    found: list[int] = []
    visited: set[int] = set()
    pending = [reference.id]
    solid_to_key = {index: key for key, index in decoder.solids.items() if key in targets}
    while pending:
        current = pending.pop()
        if current in visited or current not in decoder.instances:
            continue
        visited.add(current)
        if current in targets:
            found.append(current)
            continue
        if current in product_targets:
            found.extend(product_targets[current])
            continue
        inst = decoder.instances[current]
        names = inst.names
        if "PRODUCT_DEFINITION_SHAPE" in names:
            params = inst.record("PRODUCT_DEFINITION_SHAPE").params
            if len(params) >= 3 and isinstance(params[2], _Ref):
                pending.append(params[2].id)
        elif "PROPERTY_DEFINITION" in names or "MATERIAL_PROPERTY" in names:
            rec_name = (
                "PROPERTY_DEFINITION"
                if "PROPERTY_DEFINITION" in names
                else "MATERIAL_PROPERTY"
            )
            params = inst.record(rec_name).params
            if len(params) >= 3 and isinstance(params[2], _Ref):
                pending.append(params[2].id)
        elif "SHAPE_ASPECT" in names:
            params = inst.record("SHAPE_ASPECT").params
            if len(params) >= 3 and isinstance(params[2], _Ref):
                pending.append(params[2].id)
        elif names & _REPRESENTATIONS:
            for solid_idx in decoder.representations.get(current, ()):
                key = solid_to_key.get(solid_idx)
                if key is not None:
                    found.append(key)
    return list(dict.fromkeys(found))


def _index_general_property_names(decoder: _Decoder, /) -> dict[int, str]:
    general_prop_names: dict[int, str] = {}
    for assoc in _instances_named(
        decoder.instances, "GENERAL_PROPERTY_ASSOCIATION", by_type=decoder.by_type
    ):
        params = assoc.records[0].params
        if (
            len(params) != 4
            or not isinstance(params[2], _Ref)
            or not isinstance(params[3], _Ref)
        ):
            continue
        gp_inst = decoder.instances.get(params[2].id)
        if (
            gp_inst is None
            or gp_inst.complex
            or gp_inst.records[0].name != "GENERAL_PROPERTY"
        ):
            continue
        gp_params = gp_inst.records[0].params
        if len(gp_params) == 3 and isinstance(gp_params[1], str) and gp_params[1].strip():
            general_prop_names[params[3].id] = gp_params[1].strip()
            decoder.seen.update((assoc.id, gp_inst.id))
    return general_prop_names


def _index_property_representations(
    decoder: _Decoder, /
) -> tuple[dict[int, list[_ParsedPropertyItem]], dict[int, tuple[str, Any, bool]]]:
    prop_items_by_def: dict[int, list[_ParsedPropertyItem]] = {}
    for pdr_name in (
        "PROPERTY_DEFINITION_REPRESENTATION",
        "MATERIAL_PROPERTY_REPRESENTATION",
    ):
        for pdr in _instances_named(decoder.instances, pdr_name, by_type=decoder.by_type):
            params = pdr.records[0].params
            if len(params) < 2 or not isinstance(params[0], _Ref):
                continue
            items = _extract_representation_items(decoder, params[1])
            if items:
                prop_items_by_def.setdefault(params[0].id, []).extend(items)
                decoder.seen.add(pdr.id)
    prop_def_by_id: dict[int, tuple[str, Any, bool]] = {}
    for pd_name in ("PROPERTY_DEFINITION", "MATERIAL_PROPERTY"):
        for inst in _instances_named(decoder.instances, pd_name, by_type=decoder.by_type):
            params = inst.record(pd_name).params
            if len(params) == 3 and isinstance(params[0], str):
                prop_def_by_id[inst.id] = (
                    params[0].strip(),
                    params[2],
                    pd_name == "MATERIAL_PROPERTY",
                )
    return prop_items_by_def, prop_def_by_id


type _MaterialBucket = tuple[float | None, list[tuple[str, float | str, str | None]]]


def _attach_material_items(
    bucket: _MaterialBucket,
    items: Sequence[_ParsedPropertyItem],
    fallback_name: str,
    /,
) -> _MaterialBucket:
    density_si, extra_props = bucket
    for item in items:
        if item.is_density and item.density_si is not None:
            density_si = item.density_si
        else:
            eff_name = item.name or fallback_name
            if eff_name:
                extra_props.append((eff_name, item.value, item.unit_symbol))
    return density_si, extra_props


def _metadata_materials_and_properties(
    decoder: _Decoder, targets: dict[int, Any], /
) -> tuple[tuple[StepMaterialAssignment, ...], tuple[StepPropertyAssignment, ...]]:
    product_targets = _product_target_keys(decoder, targets)
    general_prop_names = _index_general_property_names(decoder)
    prop_items_by_def, prop_def_by_id = _index_property_representations(decoder)
    consumed_prop_defs: set[int] = set()
    material_buckets: dict[tuple[Any, str], _MaterialBucket] = {}
    entity_materials: dict[Any, list[str]] = {}
    for mat_inst in _instances_named(
        decoder.instances, "MATERIAL_DESIGNATION", by_type=decoder.by_type
    ):
        params = mat_inst.records[0].params
        if (
            len(params) != 2
            or not isinstance(params[0], str)
            or not params[0].strip()
            or not isinstance(params[1], tuple)
        ):
            continue
        mat_name = params[0].strip()
        decoder.seen.add(mat_inst.id)
        for def_ref in params[1]:
            if not isinstance(def_ref, _Ref):
                continue
            keys = _resolve_characterized_keys(decoder, def_ref, targets, product_targets)
            items: list[_ParsedPropertyItem] = []
            if def_ref.id in prop_def_by_id:
                consumed_prop_defs.add(def_ref.id)
                decoder.seen.add(def_ref.id)
                items = prop_items_by_def.get(def_ref.id, [])
            for key in keys:
                entity = targets[key]
                bucket = material_buckets.setdefault((entity, mat_name), (None, []))
                if mat_name not in entity_materials.setdefault(entity, []):
                    entity_materials[entity].append(mat_name)
                material_buckets[(entity, mat_name)] = _attach_material_items(
                    bucket, items, ""
                )
    properties_out: list[StepPropertyAssignment] = []
    for pd_id, (pd_name, target_ref, is_mat_prop) in prop_def_by_id.items():
        if pd_id in consumed_prop_defs:
            continue
        items = prop_items_by_def.get(pd_id, [])
        keys = (
            _resolve_characterized_keys(decoder, target_ref, targets, product_targets)
            if items
            else []
        )
        if not keys:
            continue
        decoder.seen.add(pd_id)
        fallback_name = general_prop_names.get(pd_id) or pd_name
        for key in keys:
            entity = targets[key]
            mat_names = entity_materials.get(entity, [])
            if mat_names and (
                is_mat_prop
                or pd_name.lower() == "material property"
                or any(item.is_density for item in items)
            ):
                bucket_key = (entity, mat_names[0])
                material_buckets[bucket_key] = _attach_material_items(
                    material_buckets[bucket_key], items, fallback_name
                )
                continue
            for item in items:
                eff_name = item.name or fallback_name
                if eff_name:
                    properties_out.append(
                        StepPropertyAssignment(
                            entity, eff_name, item.value, item.unit_symbol
                        )
                    )
    materials_out = tuple(
        StepMaterialAssignment(entity, mat_name, density_si, tuple(extra_props))
        for (entity, mat_name), (density_si, extra_props) in material_buckets.items()
    )
    return materials_out, tuple(properties_out)


def _entity_metadata(model: BRepModel, decoder: _Decoder, /) -> StepEntityMetadata:
    """Bind presentation only through explicit source entity relationships."""
    stage = decoder._stage()
    remap = stage.healed_entity_maps

    def _mapped_index(kind: str, raw_index: int) -> int | None:
        if remap is None:
            return raw_index
        table = remap.get(kind)
        if table is None:
            return raw_index
        return table.get(raw_index)

    targets: dict[int, Any] = {}
    for key, index in decoder.vertices.items():
        mapped = _mapped_index("vertex", index)
        if mapped is not None and 0 <= mapped < len(model.vertex_ids):
            targets[key] = model.vertex_ids[mapped]
    for key, edge in decoder.edges.items():
        mapped = _mapped_index("edge", edge.index)
        if mapped is not None and 0 <= mapped < len(model.edge_ids):
            targets[key] = model.edge_ids[mapped]
    for key, (index, _) in decoder.faces.items():
        mapped = _mapped_index("face", index)
        if mapped is not None and 0 <= mapped < len(model.face_ids):
            targets[key] = model.face_ids[mapped]
    for key, index in decoder.solids.items():
        mapped = _mapped_index("solid", index)
        if mapped is not None and 0 <= mapped < len(model.solid_ids):
            targets[key] = model.solid_ids[mapped]
    names: dict[int, list[str]] = {key: [] for key in targets}
    colors: dict[int, list[tuple[float, float, float]]] = {key: [] for key in targets}
    layers: dict[int, list[str]] = {key: [] for key in targets}
    _metadata_names(decoder, names)
    _metadata_product_names(decoder, names)
    _metadata_colors(decoder, colors)
    _metadata_layers(decoder, layers)
    materials, properties = _metadata_materials_and_properties(decoder, targets)
    merged_names: dict[Any, list[str]] = {}
    merged_colors: dict[Any, list[tuple[float, float, float]]] = {}
    merged_layers: dict[Any, list[str]] = {}
    for key, entity in targets.items():
        if names[key] or colors[key] or layers[key]:
            merged_names.setdefault(entity, []).extend(names[key])
            merged_colors.setdefault(entity, []).extend(colors[key])
            merged_layers.setdefault(entity, []).extend(layers[key])
    return StepEntityMetadata(
        model,
        tuple(
            StepEntityLabels(
                entity,
                names=tuple(merged_names[entity]),
                colors=tuple(merged_colors[entity]),
                layers=tuple(merged_layers[entity]),
            )
            for entity in merged_names
        ),
        materials=materials,
        properties=properties,
    )


def _coverage_classification(
    decoder: _Decoder, /
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    consumed: list[str] = []
    ignored: list[str] = []
    discarded: list[str] = []
    for identifier, instance in sorted(decoder.instances.items()):
        if identifier in decoder.ignored_units:
            ignored.append(instance.label)
        elif identifier in decoder.seen or instance.names & _ASSEMBLY_ENTITIES:
            consumed.append(instance.label)
        else:
            ignored.append(instance.label)
            if not instance.names <= _METADATA_ENTITIES:
                discarded.append(instance.label)
    return tuple(consumed), tuple(ignored), tuple(discarded)


def _import_report(
    model: BRepModel,
    schema: StepSchema,
    units: _Units,
    representation_units: tuple[tuple[str, _Units], ...],
    stage: CadStage,
    digest: str,
    decoder: _Decoder,
    tolerance_evidence: CadImportToleranceEvidence,
    /,
    *,
    compressed: bool = False,
) -> AdapterReport:
    losses: tuple[AdapterLoss, ...] = ()
    consumed, ignored, discarded = _coverage_classification(decoder)
    if discarded:
        losses = (
            AdapterLoss(
                "geometry.ignored-step-entities",
                "import",
                "dropped",
                "Ignored geometry-bearing STEP entities: " + ", ".join(discarded),
                changes_interpretation=False,
            ),
        )
    if decoder.unsupported_style_sides:
        losses += (
            AdapterLoss(
                "presentation.surface-style-side",
                "import",
                "dropped",
                "Single-sided STEP SURFACE_STYLE_USAGE records are not flattened to .BOTH.: "
                + ", ".join(sorted(decoder.unsupported_style_sides)),
                changes_interpretation=False,
            ),
        )
    losses += tolerance_evidence.losses
    losses += tuple(decoder.repairs)
    losses += cad_import_stage_losses(stage)
    uncertainty = tolerance_evidence.uncertainty
    unique_lengths = sorted({row[1].length_meters for row in representation_units})
    unique_angles = sorted({row[1].angle_radians for row in representation_units})
    length_qualifier = (
        format(float(unique_lengths[0]), ".17g") if len(unique_lengths) == 1 else "mixed"
    )
    angle_qualifier = (
        format(unique_angles[0], ".17g") if len(unique_angles) == 1 else "mixed"
    )
    qualifiers = {
        "schema": schema,
        "artifact-sha256": digest,
        "length-unit-m": length_qualifier,
        "plane-angle-unit-rad": angle_qualifier,
        "representation-length-units-m": json.dumps(
            tuple(
                (label, float(rep_units.length_meters))
                for label, rep_units in representation_units
            ),
            separators=(",", ":"),
        ),
        "representation-plane-angle-units-rad": json.dumps(
            tuple(
                (label, rep_units.angle_radians)
                for label, rep_units in representation_units
            ),
            separators=(",", ":"),
        ),
        "declared-tolerance-limit": format(tolerance_evidence.declared_limit, ".17g"),
        "carried-uncertainty": (
            "absent" if uncertainty is None else format(uncertainty, ".17g")
        ),
        "p-curves-from-file": str(stage.pcurve_origins.count("file")),
        "p-curves-recovered-exact": str(stage.pcurve_origins.count("recovered")),
        "p-curves-absent": str(stage.pcurve_origins.count("absent")),
        "coverage-consumed": json.dumps(consumed, separators=(",", ":")),
        "coverage-ignored-by-design": json.dumps(ignored, separators=(",", ":")),
        "source-uncertainties": json.dumps(
            tuple(
                (identifier, decoder.source_uncertainties.get(identifier))
                for identifier in sorted(decoder.source_uncertainty_units)
            ),
            separators=(",", ":"),
        ),
        "source-uncertainty-length-units-m": json.dumps(
            tuple(sorted(decoder.source_uncertainty_units.items())),
            separators=(",", ":"),
        ),
        **({"compressed": "gzip"} if compressed else {}),
    }
    waivers = tuple(
        AdapterWaiver(
            loss,
            f"Explicit STEP import under BRepHealingPolicy {decoder.healing_policy.policy_id} "
            "accepts this audited geometry-healing transformation.",
        )
        for loss in losses
        if loss.changes_interpretation and decoder.healing_policy is not None
    )
    unit_mappings = tuple(
        f"source length unit {float(length_m):.17g} m -> "
        f"{model.coordinate_contract.length_unit.symbol}"
        for length_m in unique_lengths
    )
    del units
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        "step",
        "phydrax-brep",
        source_id=model.source_id,
        target_id=model.model_id,
        stage="host-import",
        source_profile=AdapterFormatProfile("step", qualifiers=qualifiers),
        target_profile=AdapterFormatProfile(
            "phydrax-brep",
            qualifiers={"coordinate-contract": model.coordinate_contract.spatial_id},
        ),
        coordinate_mapping=(
            *unit_mappings,
            "assembly definition/use placements -> native assembly graph",
        ),
        preserved_fields=(
            "exact analytic and rational geometry",
            "oriented topology",
            "p-curves",
            "assembly definitions",
            "assembly uses",
            "units",
            "authored product and representation-item names",
            "RGB surface-fill colors",
            "presentation layers",
        ),
        assumptions=("external instance numbers are provenance only",)
        + decoder.orientation_assumptions,
        losses=losses,
        waivers=waivers,
    )


@checked
def decode_step_resource(
    resource: CadResource,
    policy: CadImportPolicy,
    /,
    *,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one caller-owned or mapped STEP Part 21 source."""
    try:
        decoded = _decode(resource, policy, healing_policy=healing_policy)
    except CadInterchangeError:
        raise
    except (
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as error:
        raise refuse("malformed", "DATA", f"Invalid STEP record: {error}") from error
    model, schema, units, rep_units, decoder = (
        decoded.model,
        decoded.schema,
        decoded.units,
        decoded.representation_units,
        decoded.decoder,
    )
    stage = decoder._stage()
    verified_gaps = (
        model.geometry.edge_face_gap_bounds
        if model.geometry.edge_face_gap_bounds is not None
        else (0.0,) * len(model.geometry.coedge_edges)
    )
    tolerance_evidence = build_cad_import_tolerance_evidence(
        model,
        tuple((None, value) for _, value in sorted(decoder.source_uncertainties.items())),
        unrepresentable_losses=tuple(
            unrepresentable_cad_tolerance_loss(
                f"global (#{identifier})",
                decoder.raw_source_uncertainties[f"#{identifier}"],
                source_unit,
                model.report.curve_surface_tolerance,
            )
            for identifier, source_unit in sorted(
                decoder.unrepresentable_uncertainties.items()
            )
        ),
        verified_face_gaps=verified_gaps,
    )
    metadata = _entity_metadata(model, decoder)
    report = _import_report(
        model,
        schema,
        units,
        rep_units,
        stage,
        resource.digest,
        decoder,
        tolerance_evidence,
        compressed=decoded.compressed,
    )
    unique_lengths = {row[1].length_meters for row in rep_units}
    unique_angles = {row[1].angle_radians for row in rep_units}
    common_length = (
        float(next(iter(unique_lengths))) if len(unique_lengths) == 1 else float("nan")
    )
    common_angle = next(iter(unique_angles)) if len(unique_angles) == 1 else float("nan")
    return CadImportResult(
        model=model,
        format="step",
        schema=schema,
        source_digest=resource.digest,
        source_length_unit_meters=common_length,
        source_angle_unit_radians=common_angle,
        report=report,
        coverage=stage.coverage(decoder.used),
        provenance=tuple(stage.provenance)
        + (
            ()
            if resource.source_path is None
            else (("source-path", resource.source_path),)
        ),
        entity_metadata=metadata,
        source_tolerance=max(decoder.source_uncertainties.values(), default=None),
        source_tolerances=tuple(sorted(decoder.raw_source_uncertainties.items())),
        tolerance_evidence=tolerance_evidence,
        healing_evidence=decoded.healing_evidence,
        representation_units=tuple(
            (label, float(rep_u.length_meters), rep_u.angle_radians)
            for label, rep_u in rep_units
        ),
    )


@checked
def decode_step_bytes(
    data: bytes,
    policy: CadImportPolicy,
    /,
    *,
    source_path: str | None = None,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode caller-owned STEP bytes."""
    return decode_cad_bytes(
        data,
        policy,
        decoder=partial(decode_step_resource, healing_policy=healing_policy),
        source_path=source_path,
    )


@checked
def read_step(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one descriptor-owned local STEP source."""
    return read_cad_file(
        path,
        policy,
        decoder=partial(decode_step_resource, healing_policy=healing_policy),
        trusted_root=trusted_root,
    )
