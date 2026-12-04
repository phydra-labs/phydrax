#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""OCCT BRep text TShape resolver and public reader entry points."""

from __future__ import annotations

import os
from fractions import Fraction
from functools import partial
from math import isfinite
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
from ..geometry.brep._model import BRepEntityId, BRepModel
from ..geometry.brep._patches import AbstractCurve, AbstractSurfacePatch
from ..typing import checked
from ..units._unit import UnitDefinition
from ._brep_text_scanner import (
    _Carrier,
    _decode,
    _Decoded,
    _FORMAT,
    _NATIVE_TSHAPE_KINDS,
    _profile,
    _Reference,
    _TShape,
)
from ._cad_carriers import place_curve, place_surface, RigidPlacement, surface_tag
from ._cad_certification import (
    build_cad_import_tolerance_evidence,
    CadImportToleranceEvidence,
)
from ._cad_curves import (
    eval_curve_host,
    eval_surface_host,
    recover_pcurve,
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
    unrepresentable_cad_tolerance_loss,
)
from ._cad_stage import cad_import_stage_losses, CadStage, StagedCoedge
from ._healing import BRepHealingEvidence, BRepHealingPolicy, heal_cad_stage
from ._report import (
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


def _sign(orientation: str, label: str, /) -> int:
    match orientation:
        case "+":
            return 1
        case "-":
            return -1
        case _:
            raise refuse(
                "unsupported-entity",
                label,
                f"{label}.orientation must be FORWARD or REVERSED at the native boundary; got {orientation!r}",
            )


class _Resolver:
    """Lower the located TShape graph to a native carrier/topology stage."""

    def __init__(
        self,
        decoded: _Decoded,
        policy: CadImportPolicy,
        factor: float,
        *,
        healing_policy: BRepHealingPolicy | None = None,
    ) -> None:
        self.decoded = decoded
        self.policy = policy
        points = [s.point for s in decoded.shapes.values() if s.point is not None]
        scale = max(1.0, float(np.max(np.abs(points)))) if points else 1.0
        self.stage = CadStage(
            scale,
            policy.pcurve_fit,
            relative_geometric_tolerance=policy.relative_geometric_tolerance,
            healing_tolerance=(
                healing_policy.max_healing_tolerance
                if healing_policy is not None
                else 0.0
            ),
        )
        self.vertices: dict[tuple[int, bytes], int] = {}
        self.edges: dict[tuple[int, bytes], int] = {}
        self.faces: dict[tuple[int, bytes], int] = {}
        self.solids: dict[int, int] = {}
        self.assembly_provenance: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        self.reachable = self._reachable_shape_numbers()
        self.free_shapes = self._free_shape_map()

    def _reachable_shape_numbers(self) -> tuple[int, ...]:
        if self.decoded.native_reachable is not None:
            return tuple(
                int(idx) + 1
                for idx in np.flatnonzero(self.decoded.native_reachable).tolist()
            )
        seen: set[int] = set()
        pending = [self.decoded.root.number]
        while pending:
            number = pending.pop()
            if number in seen:
                continue
            seen.add(number)
            pending.extend(
                child.number for child in reversed(self.decoded.shapes[number].children)
            )
        return tuple(sorted(seen))

    def _free_shape_map(self) -> dict[int, bool]:
        if self.decoded.native_free_shape is not None:
            free_arr = self.decoded.native_free_shape
            return {number: bool(free_arr[number - 1]) for number in self.reachable}
        body_members: set[int] = set()
        pending = [
            child.number
            for number in self.reachable
            if self.decoded.shapes[number].kind == "So"
            for child in self.decoded.shapes[number].children
        ]
        while pending:
            number = pending.pop()
            if number in body_members:
                continue
            body_members.add(number)
            pending.extend(child.number for child in self.decoded.shapes[number].children)
        free: dict[int, bool] = {}
        for number in sorted(self.reachable, reverse=True):
            shape = self.decoded.shapes[number]
            if number in body_members or shape.kind == "So":
                free[number] = False
            elif shape.kind in ("Co", "CS"):
                free[number] = any(free[child.number] for child in shape.children)
            else:
                free[number] = True
        return free

    def prestage_vertices_and_edges(self) -> None:
        """Stage reachable vertices and edges in file TShape order in a single topology walk."""
        found: list[
            tuple[str, int, _Reference, RigidPlacement, tuple[str, ...], tuple[int, ...]]
        ] = []
        seen_keys: set[tuple[str, int, bytes]] = set()
        seen_faces: set[tuple[int, bytes]] = set()

        def _try_loc(index: int) -> RigidPlacement | None:
            if 0 <= index < len(self.decoded.locations):
                return self.decoded.locations[index]
            return None

        def _record_edge(
            ref: _Reference,
            outer: RigidPlacement,
            chain: tuple[str, ...],
            loc_path: tuple[int, ...],
        ) -> None:
            shape = self.decoded.shapes[ref.number]
            if shape.kind != "Ed":
                return
            loc = _try_loc(ref.location)
            if loc is None:
                return
            located = outer.compose(loc)
            key = ("Ed", ref.number, located.key())
            if key in seen_keys:
                return
            seen_keys.add(key)
            starts = [c for c in shape.children if c.orientation == "+"]
            ends = [c for c in shape.children if c.orientation == "-"]
            if len(starts) == 1 and len(ends) == 1 and len(shape.children) == 2:
                uses = (*loc_path, ref.location)
                ed_chain = (*chain, shape.label)
                for vref in (starts[0], ends[0]):
                    vshape = self.decoded.shapes[vref.number]
                    if vshape.kind == "Ve":
                        vloc = _try_loc(vref.location)
                        if vloc is not None:
                            vkey = ("Ve", vref.number, located.compose(vloc).key())
                            if vkey not in seen_keys:
                                seen_keys.add(vkey)
                                found.append(
                                    ("Ve", vref.number, vref, located, ed_chain, uses)
                                )
            found.append(("Ed", ref.number, ref, outer, chain, loc_path))

        def _collect_face(
            ref: _Reference,
            outer: RigidPlacement,
            chain: tuple[str, ...],
            loc_path: tuple[int, ...],
        ) -> None:
            shape = self.decoded.shapes[ref.number]
            if shape.kind != "Fa":
                return
            loc = _try_loc(ref.location)
            if loc is None:
                return
            located = outer.compose(loc)
            fkey = (ref.number, located.key())
            if fkey in seen_faces:
                return
            seen_faces.add(fkey)
            fchain = (*chain, shape.label)
            floc_path = (*loc_path, ref.location)
            for wref in shape.children:
                wshape = self.decoded.shapes[wref.number]
                if wshape.kind != "Wi":
                    continue
                wloc = _try_loc(wref.location)
                if wloc is None:
                    continue
                wlocated = located.compose(wloc)
                wchain = (*fchain, wshape.label)
                wloc_path = (*floc_path, wref.location)
                for eref in wshape.children:
                    _record_edge(eref, wlocated, wchain, wloc_path)

        def _collect_shell(
            ref: _Reference,
            outer: RigidPlacement,
            chain: tuple[str, ...],
            loc_path: tuple[int, ...],
        ) -> None:
            shape = self.decoded.shapes[ref.number]
            if shape.kind != "Sh":
                return
            loc = _try_loc(ref.location)
            if loc is None:
                return
            located = outer.compose(loc)
            schain = (*chain, shape.label)
            sloc_path = (*loc_path, ref.location)
            for fref in shape.children:
                _collect_face(fref, located, schain, sloc_path)

        identity = RigidPlacement.identity()
        pending_so = [self.decoded.root]
        seen_so: set[int] = set()
        while pending_so:
            ref = pending_so.pop()
            if ref.number in seen_so:
                continue
            seen_so.add(ref.number)
            shape = self.decoded.shapes[ref.number]
            if shape.kind == "So":
                if ref.orientation == "+":
                    so_chain = (shape.label, shape.label)
                    for sh_ref in shape.children:
                        _collect_shell(sh_ref, identity, so_chain, ())
            elif shape.kind in ("Co", "CS"):
                pending_so.extend(reversed(shape.children))

        pending_free: list[tuple[str, Any, Any]] = [
            ("visit", self.decoded.root, identity)
        ]
        chain_path: list[str] = []
        loc_stack: list[int] = []
        while pending_free:
            action, current, outer = pending_free.pop()
            if action == "exit":
                chain_path.pop()
                loc_stack.pop()
                continue
            shape = self.decoded.shapes[current.number]
            ct = tuple(chain_path)
            lt = tuple(loc_stack)
            if shape.kind in ("Co", "CS"):
                if current.orientation != "+" or not self.free_shapes[shape.number]:
                    continue
                loc = _try_loc(current.location)
                if loc is None:
                    continue
                located = outer.compose(loc)
                chain_path.append(shape.label)
                loc_stack.append(current.location)
                pending_free.append(("exit", None, None))
                for child in reversed(shape.children):
                    pending_free.append(("visit", child, located))
            elif shape.kind == "Sh":
                _collect_shell(current, outer, ct, lt)
            elif shape.kind == "Fa":
                _collect_face(current, outer, ct, lt)
            elif shape.kind == "Ed" and current.orientation == "+":
                _record_edge(current, outer, ct, lt)
            elif shape.kind == "Ve" and current.orientation == "+":
                loc = _try_loc(current.location)
                if loc is not None:
                    vkey = ("Ve", current.number, outer.compose(loc).key())
                    if vkey not in seen_keys:
                        seen_keys.add(vkey)
                        found.append(("Ve", current.number, current, outer, ct, lt))

        for kind, _, ref, placement, chain, loc_path in sorted(
            found, key=lambda item: (item[0] != "Ve", -item[1])
        ):
            if kind == "Ve":
                self.vertex(ref, placement, chain, location_path=loc_path)
            else:
                self.edge(ref, placement, chain, location_path=loc_path)

    @staticmethod
    def _reference_label(shape: _TShape, location_path: tuple[int, ...]) -> str:
        locations = tuple(location for location in location_path if location != 0)
        suffix = (
            "" if not locations else f" [location refs:{','.join(map(str, locations))}]"
        )
        return shape.label + suffix

    def _location(self, index: int, label: str) -> RigidPlacement:
        if not 0 <= index < len(self.decoded.locations):
            raise refuse(
                "dangling-reference",
                label,
                f"{label}.location_reference must lie between 0 and {len(self.decoded.locations) - 1}; got {index}",
            )
        return self.decoded.locations[index]

    def _shape(self, reference: _Reference, kind: str, chain: tuple[str, ...]) -> _TShape:
        shape = self.decoded.shapes[reference.number]
        if shape.kind != kind:
            raise refuse(
                "malformed",
                shape.label,
                f"{shape.label}.subshape_kind must equal {kind!r}; got {shape.kind!r}",
                chain,
            )
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return shape

    def _carrier(
        self, table: list[_Carrier], index: int, chain: tuple[str, ...], what: str
    ) -> _Carrier:
        if not 1 <= index <= len(table):
            raise refuse(
                "dangling-reference",
                chain[-1],
                f"{chain[-1]}.{what.lower()}_reference must lie between 1 and {len(table)}; got {index}",
                chain,
            )
        carrier = table[index - 1]
        if carrier.value is None:
            raise refuse("unsupported-entity", carrier.label, str(carrier.refusal), chain)
        return carrier

    def vertex(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> int:
        shape = self._shape(reference, "Ve", chain)
        located = placement.compose(self._location(reference.location, shape.label))
        key = (reference.number, located.key())
        if key not in self.vertices:
            if shape.point is None:
                raise RuntimeError(
                    f"{shape.label}.point must be present after decoding; got None"
                )
            self.vertices[key] = self.stage.vertex(
                located.point(shape.point),
                self._reference_label(shape, (*location_path, reference.location)),
            )
        return self.vertices[key]

    def edge(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> tuple[int, _TShape, RigidPlacement]:
        shape = self._shape(reference, "Ed", chain)
        chain = (*chain, shape.label)
        located = placement.compose(self._location(reference.location, shape.label))
        key = (reference.number, located.key())
        if key in self.edges:
            return self.edges[key], shape, located
        if not shape.same_parameter:
            raise refuse(
                "unsupported-entity",
                shape.label,
                f"{shape.label}.same_parameter must be true for supplied p-curves; got {shape.same_parameter!r}",
                chain,
            )
        starts = [child for child in shape.children if child.orientation == "+"]
        ends = [child for child in shape.children if child.orientation == "-"]
        if len(starts) != 1 or len(ends) != 1 or len(shape.children) != 2:
            raise refuse(
                "unsupported-entity",
                shape.label,
                f"{shape.label}.vertices must contain one FORWARD and one REVERSED use; got forward={len(starts)}, reversed={len(ends)}, total={len(shape.children)}",
                chain,
            )
        uses = (*location_path, reference.location)
        start = self.vertex(starts[0], located, chain, location_path=uses)
        end = self.vertex(ends[0], located, chain, location_path=uses)
        curves = [r for r in shape.representations if r.kind == 1]
        if shape.degenerated:
            if start != end:
                raise refuse(
                    "malformed",
                    shape.label,
                    f"{shape.label}.degenerated_vertices must resolve to one vertex; got start={start}, end={end}",
                    chain,
                )
            surfaces = [r for r in shape.representations if r.kind in (2, 3)]
            if not surfaces:
                raise refuse(
                    "malformed",
                    shape.label,
                    f"{shape.label}.degenerated_pcurves must contain a surface representation; got count={len(surfaces)}",
                    chain,
                )
            index = self.stage.degenerate(start, surfaces[0].first, surfaces[0].last)
            self.stage.provenance.append(
                (f"edge:{index}", self._reference_label(shape, uses))
            )
            self.stage.degenerate_edges -= 1
        else:
            if len(curves) != 1:
                raise refuse(
                    "unsupported-entity",
                    shape.label,
                    f"{shape.label}.spatial_curves must contain one 3D representation; got count={len(curves)}",
                    chain,
                )
            representation = curves[0]
            carrier = self._carrier(
                self.decoded.curves, representation.curve, (*chain, "Curves"), "Curve"
            )
            match carrier.value:
                case AbstractCurve():
                    pass
                case _:
                    raise RuntimeError(
                        f"{carrier.label}.carrier must be a curve; got {type(carrier.value).__name__}"
                    )
            curve = place_curve(
                carrier.value,
                located.compose(self._location(representation.location, shape.label)),
                carrier.label,
            )
            first, last = representation.first, representation.last
            first *= carrier.parameter_factor
            last *= carrier.parameter_factor
            if carrier.trim is not None and (
                first < min(carrier.trim) - 1.0e-9 or last > max(carrier.trim) + 1.0e-9
            ):
                raise refuse(
                    "inconsistent-geometry",
                    carrier.label,
                    f"{shape.label}.parameter_range must lie within its carrier trim with 1e-9 endpoint allowance; got range={(first, last)!r}, trim={carrier.trim!r}",
                    chain,
                )
            try:
                index = self.stage.edge(
                    curve,
                    start,
                    end,
                    self._reference_label(shape, uses),
                    parameter_range=(first, last),
                )
            except ValueError as error:
                raise refuse(
                    "inconsistent-geometry", shape.label, str(error), chain
                ) from error
        self.edges[key] = index
        return index, shape, located

    def coedge_pcurve(
        self,
        shape: _TShape,
        located: RigidPlacement,
        face: _TShape,
        surface: RigidPlacement,
        sense: int,
        chain: tuple[str, ...],
    ) -> tuple[AbstractCurve | None, float, float]:
        target = surface.key()
        for representation in shape.representations:
            if (
                representation.kind not in (2, 3)
                or representation.surface != face.surface
            ):
                continue
            placed = located.compose(self._location(representation.location, shape.label))
            if placed.key() != target:
                continue
            index = representation.curve
            if representation.kind == 3 and sense < 0:
                index = representation.second
            carrier = self._carrier(
                self.decoded.curves2d, index, (*chain, shape.label, "Curve2ds"), "Curve2d"
            )
            edge_curves = [r for r in shape.representations if r.kind == 1]
            if edge_curves and (
                edge_curves[0].first != representation.first
                or edge_curves[0].last != representation.last
            ):
                raise refuse(
                    "unsupported-entity",
                    shape.label,
                    f"{shape.label}.pcurve_range must equal its 3D representation range; got pcurve={(representation.first, representation.last)!r}, spatial={(edge_curves[0].first, edge_curves[0].last)!r}",
                    chain,
                )
            if carrier.trim is not None and (
                representation.first < carrier.trim[0]
                or representation.last > carrier.trim[1]
            ):
                raise refuse(
                    "inconsistent-geometry",
                    carrier.label,
                    f"{shape.label}.pcurve_range must lie within its carrier trim; got range={(representation.first, representation.last)!r}, trim={carrier.trim!r}",
                    (*chain, shape.label, "Curve2ds"),
                )
            pcurve = carrier.value
            match pcurve:
                case AbstractCurve():
                    pass
                case _:
                    raise RuntimeError(
                        f"{carrier.label}.carrier must be a parameter curve; got {type(pcurve).__name__}"
                    )
            return pcurve, representation.first, representation.last
        spatial = [r for r in shape.representations if r.kind == 1]
        if len(spatial) == 1 and not shape.degenerated:
            return None, spatial[0].first, spatial[0].last
        raise refuse(
            "unsupported-entity",
            shape.label,
            f"{shape.label}.omitted_pcurve must have one nondegenerate explicit 3D carrier; got spatial_count={len(spatial)}, degenerated={shape.degenerated!r}",
            chain,
        )

    def _vertex_key(
        self, shape: _TShape, located: RigidPlacement, orientation: str
    ) -> tuple[int, bytes]:
        for child in shape.children:
            if child.orientation == orientation:
                placed = located.compose(self._location(child.location, shape.label))
                return child.number, placed.key()
        raise refuse(
            "unsupported-entity",
            shape.label,
            f"{shape.label}.vertex_uses must include orientation {orientation!r}; got orientations={tuple(child.orientation for child in shape.children)!r}",
        )

    def wire(
        self,
        wire: _TShape,
        reference: _Reference,
        located: RigidPlacement,
        face: _TShape,
        surface: RigidPlacement,
        surface_factors: tuple[float, float],
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
        face_patch: AbstractSurfacePatch,
    ) -> list[StagedCoedge]:
        wire_located = located.compose(self._location(reference.location, wire.label))
        wire_sign = _sign(reference.orientation, wire.label)
        uses = []
        for edge_reference in wire.children:
            sense = wire_sign * _sign(edge_reference.orientation, wire.label)
            stored = sense
            shape = self._shape(edge_reference, "Ed", (*chain, wire.label))
            edge_located = wire_located.compose(
                self._location(edge_reference.location, shape.label)
            )
            pcurve, first, last = self.coedge_pcurve(
                shape, edge_located, face, surface, stored, (*chain, wire.label)
            )
            if pcurve is None:
                edge, _, _ = self.edge(
                    edge_reference,
                    wire_located,
                    (*chain, wire.label),
                    location_path=(*location_path, reference.location),
                )
                curve_index = self.stage.edge_curves[edge]
                if curve_index < 0:
                    raise refuse(
                        "unsupported-entity",
                        shape.label,
                        f"{shape.label}.collapsed_pcurve must be declared; got pcurve=None, curve_index={curve_index}",
                        (*chain, wire.label),
                    )
                native_first, native_last = self.stage.edge_ranges[edge]
                try:
                    recovered = recover_pcurve(
                        face_patch, self.stage.curves[curve_index], None
                    )
                except ValueError as error:
                    raise refuse(
                        "unsupported-entity",
                        shape.label,
                        str(error),
                        (*chain, wire.label),
                    ) from error
                ends = eval_curve_host(
                    recovered, np.asarray((native_first, native_last), dtype=np.float64)
                )
            else:
                ends = eval_curve_host(
                    pcurve, np.asarray((first, last), dtype=np.float64)
                )
            keys = (
                self._vertex_key(shape, edge_located, "+"),
                self._vertex_key(shape, edge_located, "-"),
            )
            if sense < 0:
                ends, keys = ends[::-1], keys[::-1]
            uses.append((edge_reference, shape, sense, pcurve, ends, keys))
        if not uses:
            raise refuse(
                "malformed",
                wire.label,
                f"{wire.label}.edges must be nonempty; got count={len(uses)}",
                chain,
            )
        order = [0]
        remaining = set(range(1, len(uses)))
        while remaining:
            _, _, _, _, ends, keys = uses[order[-1]]
            candidates = [i for i in remaining if uses[i][5][0] == keys[1]]
            scale = 1.0e-7 * max(1.0, float(np.max(np.abs(ends))))
            continuous = [
                i for i in candidates if np.max(np.abs(uses[i][4][0] - ends[1])) <= scale
            ]
            chosen = continuous if continuous else candidates
            if len(chosen) != 1:
                raise refuse(
                    "inconsistent-geometry",
                    wire.label,
                    f"{wire.label}.successor must be unique at the current endpoint; got candidates={len(candidates)}, continuous={len(continuous)}, selected={len(chosen)}",
                    chain,
                )
            order.append(chosen[0])
            remaining.discard(chosen[0])
        loop = []
        for index in order:
            edge_reference, shape, sense, pcurve, _, _ = uses[index]
            edge, _, _ = self.edge(
                edge_reference,
                wire_located,
                (*chain, wire.label),
                location_path=(*location_path, reference.location),
            )
            parameter_factor = 1.0
            if not shape.degenerated:
                representation = next(r for r in shape.representations if r.kind == 1)
                parameter_factor = self.decoded.curves[
                    representation.curve - 1
                ].parameter_factor
            if pcurve is None:
                honored = None
            else:
                try:
                    honored = transform_pcurve(pcurve, surface_factors, parameter_factor)
                except ValueError as error:
                    raise refuse(
                        "unsupported-entity",
                        shape.label,
                        str(error),
                        (*chain, wire.label, "Curve2ds"),
                    ) from error
            loop.append(
                StagedCoedge(
                    edge,
                    sense,
                    honored,
                    shape.label,
                    origin="absent" if honored is None else "file",
                )
            )
        return loop

    def face(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        orientation: int,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> int:
        shape = self._shape(reference, "Fa", chain)
        chain = (*chain, shape.label)
        located = placement.compose(self._location(reference.location, shape.label))
        key = (reference.number, located.key())
        if key in self.faces:
            return self.faces[key]
        carrier = self._carrier(
            self.decoded.surfaces, shape.surface, (*chain, "Surfaces"), "Surface"
        )
        surface = located.compose(self._location(shape.surface_location, shape.label))
        raw = carrier.value
        match raw:
            case AbstractSurfacePatch():
                pass
            case _:
                raise RuntimeError(
                    f"{carrier.label}.carrier must be a surface; got {type(raw).__name__}"
                )
        patch = place_surface(raw, surface, carrier.label)
        loops = []
        for wire_reference in shape.children:
            wire = self._shape(wire_reference, "Wi", chain)
            loops.append(
                self.wire(
                    wire,
                    wire_reference,
                    located,
                    shape,
                    surface,
                    (carrier.u_factor, carrier.v_factor),
                    chain,
                    location_path=(*location_path, reference.location),
                    face_patch=patch,
                )
            )
        if not loops:
            loops = [self.stage.natural_loop(patch, shape.label)]
        if carrier.surface_trim is not None:
            u0, u1, v0, v1 = carrier.surface_trim
            lower = np.asarray((u0, v0), dtype=np.float64)
            upper = np.asarray((u1, v1), dtype=np.float64)
            for loop in loops:
                for coedge in loop:
                    first, last = self.stage.edge_ranges[coedge.edge]
                    if coedge.pcurve is None:
                        raise refuse(
                            "inconsistent-geometry",
                            shape.label,
                            f"{shape.label}.surface_trim_pcurve must be declared; got coedge={coedge.label!r}, pcurve=None",
                            chain,
                        )
                    box = np.asarray(
                        coedge.pcurve.bounding_box(first, last), dtype=np.float64
                    )
                    if np.any(box[0] < lower - 1.0e-9) or np.any(box[1] > upper + 1.0e-9):
                        raise refuse(
                            "inconsistent-geometry",
                            shape.label,
                            f"{shape.label}.pcurve_bounds must lie inside its rectangular trim with 1e-9 coordinate allowance; got box={box!r}, trim={carrier.surface_trim!r}",
                            chain,
                        )
        index = self.stage.face(
            patch,
            loops,
            orientation,
            surface_tag(patch),
            self._reference_label(shape, (*location_path, reference.location)),
            outer_known=False,
        )
        self.faces[key] = index
        return index

    def shell(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> int:
        shape = self._shape(reference, "Sh", chain)
        chain = (*chain, shape.label)
        located = placement.compose(self._location(reference.location, shape.label))
        sign = _sign(reference.orientation, shape.label)
        faces, orientations = [], []
        for child in shape.children:
            use = sign * _sign(child.orientation, shape.label)
            face = self.face(
                child,
                located,
                use,
                chain,
                location_path=(*location_path, reference.location),
            )
            faces.append(face)
            orientations.append(use * self.stage.faces[face].orientation)
        if not faces:
            raise refuse(
                "malformed",
                shape.label,
                f"{shape.label}.faces must be nonempty; got count={len(faces)}",
                chain,
            )
        self.stage.shells.append((faces, True))
        self.stage.shell_orientations[len(self.stage.shells) - 1] = orientations
        self.stage.provenance.append(
            (
                f"shell:{len(self.stage.shells) - 1}",
                self._reference_label(shape, (*location_path, reference.location)),
            )
        )
        return len(self.stage.shells) - 1

    def solid(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> None:
        shape = self._shape(reference, "So", chain)
        if _sign(reference.orientation, shape.label) < 0:
            raise refuse(
                "unsupported-entity",
                shape.label,
                f"{shape.label}.solid_orientation must be FORWARD; got {reference.orientation!r}",
                chain,
            )
        self._location(reference.location, shape.label)
        if reference.number not in self.solids:
            identity = RigidPlacement.identity()
            shells = [
                self.shell(child, identity, (*chain, shape.label))
                for child in shape.children
            ]
            if not shells:
                raise refuse(
                    "malformed",
                    shape.label,
                    f"{shape.label}.shells must be nonempty; got count={len(shells)}",
                    chain,
                )
            if len(shells) > 1:
                shells = self._order_solid_shells(shells, shape.label, chain)
            self.stage.solids.append(shells)
            self.solids[reference.number] = len(self.stage.solids) - 1
            self.stage.provenance.append(
                (f"solid:{self.solids[reference.number]}", shape.label)
            )

    def _face_bbox(self, face_index: int) -> tuple[np.ndarray, np.ndarray]:
        staged_face = self.stage.faces[face_index]
        lows: list[np.ndarray] = []
        highs: list[np.ndarray] = []
        uv_lows: list[np.ndarray] = []
        uv_highs: list[np.ndarray] = []
        for loop in staged_face.loops:
            for coedge in loop:
                for vertex in self.stage.edge_vertices[coedge.edge]:
                    point = np.asarray(self.stage.vertices[vertex], dtype=np.float64)
                    lows.append(point)
                    highs.append(point)
                first, last = self.stage.edge_ranges[coedge.edge]
                curve_index = self.stage.edge_curves[coedge.edge]
                if curve_index >= 0:
                    curve = self.stage.curves[curve_index]
                    try:
                        cbox = np.asarray(
                            curve.bounding_box(first, last), dtype=np.float64
                        )
                        if cbox.shape == (2, 3) and np.all(np.isfinite(cbox)):
                            lows.append(cbox[0])
                            highs.append(cbox[1])
                    except (ValueError, NotImplementedError):
                        pts = eval_curve_host(
                            curve, np.linspace(first, last, 17, dtype=np.float64)
                        )
                        lows.append(np.min(pts, axis=0))
                        highs.append(np.max(pts, axis=0))
                pcurve = coedge.pcurve
                if pcurve is None and curve_index >= 0:
                    try:
                        pcurve = recover_pcurve(
                            staged_face.patch, self.stage.curves[curve_index], None
                        )
                    except ValueError:
                        pcurve = None
                if pcurve is not None:
                    try:
                        pbox = np.asarray(
                            pcurve.bounding_box(first, last), dtype=np.float64
                        )
                        if pbox.shape == (2, 2) and np.all(np.isfinite(pbox)):
                            uv_lows.append(pbox[0])
                            uv_highs.append(pbox[1])
                    except (ValueError, NotImplementedError):
                        uvs = eval_curve_host(
                            pcurve, np.linspace(first, last, 17, dtype=np.float64)
                        )
                        uv_lows.append(np.min(uvs, axis=0))
                        uv_highs.append(np.max(uvs, axis=0))
        if uv_lows and uv_highs:
            uv_lo = np.min(np.stack(uv_lows, axis=0), axis=0)
            uv_hi = np.max(np.stack(uv_highs, axis=0), axis=0)
            uv_box = np.stack((uv_lo, uv_hi), axis=0)
            try:
                sbox = np.asarray(
                    staged_face.patch.bounding_box(uv_box), dtype=np.float64
                )
                if sbox.shape == (2, 3) and np.all(np.isfinite(sbox)):
                    lows.append(sbox[0])
                    highs.append(sbox[1])
            except (ValueError, NotImplementedError):
                us = np.linspace(float(uv_lo[0]), float(uv_hi[0]), 17, dtype=np.float64)
                vs = np.linspace(float(uv_lo[1]), float(uv_hi[1]), 17, dtype=np.float64)
                uu, vv = np.meshgrid(us, vs, indexing="ij")
                grid = np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1)
                pts = eval_surface_host(staged_face.patch, grid)
                lows.append(np.min(pts, axis=0))
                highs.append(np.max(pts, axis=0))
        return (
            np.min(np.stack(lows, axis=0), axis=0),
            np.max(np.stack(highs, axis=0), axis=0),
        )

    def _shell_bbox(self, shell: int) -> tuple[np.ndarray, np.ndarray]:
        boxes = [self._face_bbox(face) for face in self.stage.shells[shell][0]]
        low = np.min(np.stack([box[0] for box in boxes], axis=0), axis=0)
        high = np.max(np.stack([box[1] for box in boxes], axis=0), axis=0)
        return low, high

    def _order_solid_shells(
        self, shells: list[int], label: str, chain: tuple[str, ...]
    ) -> list[int]:
        bboxes = {shell: self._shell_bbox(shell) for shell in shells}
        extents = {
            shell: float(np.linalg.norm(high - low))
            for shell, (low, high) in bboxes.items()
        }
        volumes = {
            shell: float(np.prod(np.maximum(high - low, 0.0)))
            for shell, (low, high) in bboxes.items()
        }
        max_extent = max(extents.values(), default=1.0)
        tol = 1.0e-9 * max(1.0, max_extent)
        enclosing = [
            shell
            for shell in shells
            if all(
                bool(
                    np.all(bboxes[shell][0] <= bboxes[other][0] + tol)
                    and np.all(bboxes[shell][1] >= bboxes[other][1] - tol)
                )
                for other in shells
                if other != shell
            )
        ]
        if len(enclosing) == 1:
            outer = enclosing[0]
            voids = [shell for shell in shells if shell != outer]
            voids.sort(key=lambda shell: (-extents[shell], -volumes[shell], shell))
            return [outer, *voids]
        if len(enclosing) > 1:
            strict_outer = [
                shell
                for shell in enclosing
                if all(
                    volumes[shell] > volumes[other] + tol
                    or extents[shell] > extents[other] + tol
                    for other in enclosing
                    if other != shell
                )
            ]
            if len(strict_outer) == 1:
                outer = strict_outer[0]
                voids = [shell for shell in shells if shell != outer]
                voids.sort(key=lambda shell: (-extents[shell], -volumes[shell], shell))
                return [outer, *voids]
        raise refuse(
            "inconsistent-geometry",
            label,
            f"{label}.shells must have a unique enclosing exterior shell; got unresolved shell nesting.",
            chain,
        )

    def stage_solid_definitions(self) -> None:
        pending = [self.decoded.root]
        seen: set[int] = set()
        identity = RigidPlacement.identity()
        while pending:
            reference = pending.pop()
            if reference.number in seen:
                continue
            seen.add(reference.number)
            shape = self.decoded.shapes[reference.number]
            if shape.kind == "So":
                self.solid(reference, identity, (shape.label,))
            elif shape.kind in ("Co", "CS"):
                pending.extend(reversed(shape.children))

    @staticmethod
    def _assembly_placement(placement: RigidPlacement, /) -> BRepAffinePlacement:
        matrix = placement.matrix()
        rows = tuple(tuple(Fraction(float(value)) for value in row) for row in matrix) + (
            (Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
        )
        return BRepAffinePlacement(rows)

    def assembly_graph(self) -> BRepAssemblyGraph:
        assembly_nodes, assembly_content = self._classify_reachable_assembly()
        definitions = self._bind_assembly_definitions(assembly_nodes)

        root = self.decoded.root
        root_shape = self.decoded.shapes[root.number]
        roots: list[BRepAssemblyUse] = []
        if root_shape.kind == "So":
            if _sign(root.orientation, root_shape.label) < 0:
                raise refuse(
                    "unsupported-entity",
                    root_shape.label,
                    f"{root_shape.label}.solid_orientation must be FORWARD; got {root.orientation!r}",
                )
            solid_index = self.solids.get(root.number)
            if solid_index is None:
                raise refuse(
                    "inconsistent-geometry",
                    root_shape.label,
                    "The source root solid was not staged.",
                )
            roots.append(
                BRepAssemblyUse(
                    "root",
                    self._assembly_placement(
                        self._location(root.location, root_shape.label)
                    ),
                    solid_index=solid_index,
                )
            )
        elif root_shape.kind in ("Co", "CS"):
            if (
                assembly_content[root.number]
                and _sign(root.orientation, root_shape.label) < 0
            ):
                raise refuse(
                    "unsupported-entity",
                    root_shape.label,
                    f"{root_shape.label}.compound_orientation must be FORWARD; got {root.orientation!r}",
                )
            root_placement = self._location(root.location, root_shape.label)
            if assembly_nodes[root.number]:
                roots.append(
                    BRepAssemblyUse(
                        "root",
                        self._assembly_placement(root_placement),
                        definition_id=f"brep-text-definition-{root.number}",
                    )
                )
            else:
                for index, reference in enumerate(root_shape.children):
                    target = self.decoded.shapes[reference.number]
                    use_id = f"root-{index}"
                    placement = self._assembly_placement(root_placement).compose(
                        self._assembly_placement(
                            self._location(reference.location, target.label)
                        )
                    )
                    if target.kind == "So":
                        if _sign(reference.orientation, target.label) < 0:
                            raise refuse(
                                "unsupported-entity",
                                target.label,
                                f"{target.label}.solid_orientation must be FORWARD; got {reference.orientation!r}",
                            )
                        solid_index = self.solids.get(reference.number)
                        if solid_index is None:
                            raise refuse(
                                "inconsistent-geometry",
                                target.label,
                                "A source solid referenced by an assembly root was not staged.",
                            )
                        roots.append(
                            BRepAssemblyUse(use_id, placement, solid_index=solid_index)
                        )
                    elif target.kind in ("Co", "CS") and assembly_nodes[target.number]:
                        if _sign(reference.orientation, target.label) < 0:
                            raise refuse(
                                "unsupported-entity",
                                target.label,
                                f"{target.label}.compound_orientation must be FORWARD; got {reference.orientation!r}",
                            )
                        roots.append(
                            BRepAssemblyUse(
                                use_id,
                                placement,
                                definition_id=f"brep-text-definition-{target.number}",
                            )
                        )
                    else:
                        if (
                            target.kind in ("Co", "CS")
                            and assembly_content[target.number]
                        ):
                            raise refuse(
                                "unsupported-entity",
                                target.label,
                                f"{target.label}.nested_mixed_assembly_container "
                                "must be representable by native assembly "
                                "definitions and free geometry",
                            )
                        continue
                    self.assembly_provenance[assembly_use_label(None, use_id)] = (
                        self._reference_label(target, (root.location, reference.location))
                    )
        if any(use.use_id == "root" for use in roots):
            self.assembly_provenance[assembly_use_label(None, "root")] = (
                f"{root.orientation}{root.number} {root.location}"
            )
        graph = BRepAssemblyGraph(
            tuple(roots), tuple(definitions), len(self.stage.solids)
        )
        self.stage.assembly_graph = graph
        return graph

    def _classify_reachable_assembly(self) -> tuple[dict[int, bool], dict[int, bool]]:
        assembly_nodes: dict[int, bool] = {}
        assembly_content: dict[int, bool] = {}
        state: dict[int, int] = {}
        for start in self.reachable:
            pending: list[tuple[int, bool]] = [(start, False)]
            while pending:
                number, exiting = pending.pop()
                shape = self.decoded.shapes[number]
                if exiting:
                    state[number] = 2
                    if shape.kind == "So":
                        assembly_nodes[number] = True
                        assembly_content[number] = True
                    elif shape.kind in ("Co", "CS"):
                        assembly_nodes[number] = all(
                            child.kind == "So"
                            or (
                                child.kind in ("Co", "CS")
                                and assembly_nodes[child.number]
                            )
                            for child in (
                                self.decoded.shapes[reference.number]
                                for reference in shape.children
                            )
                        )
                        assembly_content[number] = not shape.children or any(
                            assembly_content[reference.number]
                            for reference in shape.children
                        )
                    else:
                        assembly_nodes[number] = False
                        assembly_content[number] = False
                    continue
                status = state.get(number, 0)
                if status == 2:
                    continue
                if status == 1:
                    raise refuse(
                        "cyclic-reference",
                        shape.label,
                        f"{shape.label}.children must not revisit an active TShape; got TShapes#{number}",
                    )
                state[number] = 1
                pending.append((number, True))
                for reference in reversed(shape.children):
                    child_state = state.get(reference.number, 0)
                    if child_state == 1:
                        target = self.decoded.shapes[reference.number]
                        raise refuse(
                            "cyclic-reference",
                            target.label,
                            f"{shape.label}.children must not reference an active TShape; got {target.label}",
                        )
                    if child_state == 0:
                        pending.append((reference.number, False))
        return assembly_nodes, assembly_content

    def _bind_assembly_definitions(
        self, assembly_nodes: dict[int, bool]
    ) -> list[BRepAssemblyDefinition]:
        definitions: list[BRepAssemblyDefinition] = []
        for number in self.reachable:
            shape = self.decoded.shapes[number]
            if shape.kind not in ("Co", "CS") or not assembly_nodes[number]:
                continue
            definition_id = f"brep-text-definition-{number}"
            uses: list[BRepAssemblyUse] = []
            for index, reference in enumerate(shape.children):
                target = self.decoded.shapes[reference.number]
                use_id = f"brep-text-use-{number}-{index}"
                placement = self._assembly_placement(
                    self._location(reference.location, target.label)
                )
                if target.kind == "So":
                    if _sign(reference.orientation, target.label) < 0:
                        raise refuse(
                            "unsupported-entity",
                            target.label,
                            f"{target.label}.solid_orientation must be FORWARD; got {reference.orientation!r}",
                        )
                    solid_index = self.solids.get(reference.number)
                    if solid_index is None:
                        raise refuse(
                            "inconsistent-geometry",
                            target.label,
                            "A source solid referenced by an assembly use was not staged.",
                        )
                    uses.append(
                        BRepAssemblyUse(use_id, placement, solid_index=solid_index)
                    )
                else:
                    if _sign(reference.orientation, target.label) < 0:
                        raise refuse(
                            "unsupported-entity",
                            target.label,
                            f"{target.label}.compound_orientation must be FORWARD; got {reference.orientation!r}",
                        )
                    uses.append(
                        BRepAssemblyUse(
                            use_id,
                            placement,
                            definition_id=f"brep-text-definition-{target.number}",
                        )
                    )
                self.assembly_provenance[assembly_use_label(definition_id, use_id)] = (
                    self._reference_label(target, (reference.location,))
                )
            definitions.append(BRepAssemblyDefinition(definition_id, tuple(uses)))
            self.assembly_provenance[f"assembly-definition:{definition_id}"] = shape.label
        return definitions

    def walk(
        self,
        reference: _Reference,
        placement: RigidPlacement,
        chain: tuple[str, ...],
        *,
        location_path: tuple[int, ...] = (),
    ) -> None:
        pending: list[tuple[str, Any, Any]] = [("visit", reference, placement)]
        chain_path = list(chain)
        locations = list(location_path)
        while pending:
            action, current, outer = pending.pop()
            if action == "exit":
                chain_path.pop()
                locations.pop()
                continue
            current_reference = current
            current_placement = outer
            shape = self.decoded.shapes[current_reference.number]
            chain_tuple = tuple(chain_path)
            location_tuple = tuple(locations)
            match shape.kind:
                case "Co" | "CS":
                    if _sign(current_reference.orientation, shape.label) < 0:
                        raise refuse(
                            "unsupported-entity",
                            shape.label,
                            f"{shape.label}.compound_orientation must be FORWARD; got {current_reference.orientation!r}",
                            chain_tuple,
                        )
                    self._shape(current_reference, shape.kind, chain_tuple)
                    if not self.free_shapes[shape.number]:
                        continue
                    located = current_placement.compose(
                        self._location(current_reference.location, shape.label)
                    )
                    chain_path.append(shape.label)
                    locations.append(current_reference.location)
                    pending.append(("exit", None, None))
                    for child in reversed(shape.children):
                        pending.append(("visit", child, located))
                case "So":
                    continue
                case "Sh":
                    shell = self.shell(
                        current_reference,
                        current_placement,
                        chain_tuple,
                        location_path=location_tuple,
                    )
                    self.stage.shells[shell] = (self.stage.shells[shell][0], False)
                case "Fa":
                    self.face(
                        current_reference,
                        current_placement,
                        _sign(current_reference.orientation, shape.label),
                        chain_tuple,
                        location_path=location_tuple,
                    )
                case "Ed" | "Ve":
                    if _sign(current_reference.orientation, shape.label) < 0:
                        raise refuse(
                            "unsupported-entity",
                            shape.label,
                            f"{shape.label}.free_orientation must be FORWARD; got {current_reference.orientation!r}",
                            chain_tuple,
                        )
                    if shape.kind == "Ed":
                        self.edge(
                            current_reference,
                            current_placement,
                            chain_tuple,
                            location_path=location_tuple,
                        )
                    else:
                        self.vertex(
                            current_reference,
                            current_placement,
                            chain_tuple,
                            location_path=location_tuple,
                        )
                case _:
                    raise refuse(
                        "unsupported-entity",
                        shape.label,
                        f"{shape.label}.free_kind must have a native boundary representation; got {shape.kind!r}",
                        chain_tuple,
                    )


class _SourceTolerances(StrictModule):
    maximum: float | None = eqx.field(static=True)
    evidence: CadImportToleranceEvidence = eqx.field(static=True)
    declarations: tuple[tuple[str, float], ...] = eqx.field(static=True)
    unrepresentable_count: int = eqx.field(static=True)


def _source_tolerances(
    decoded: _Decoded,
    model: BRepModel,
    provenance: list[tuple[str, str]],
    factor: float,
    unit: UnitDefinition,
) -> _SourceTolerances:
    declared: list[tuple[BRepEntityId | None, float]] = []
    unrepresentable: dict[str, AdapterLoss] = {}
    converted_bounds: list[float] = []
    for label, external in provenance:
        if not external.startswith("TShapes#"):
            continue
        kind, _, native_index = label.partition(":")
        match kind:
            case "vertex":
                entity = model.vertex_ids[int(native_index)]
            case "edge":
                entity = model.edge_ids[int(native_index)]
            case "face":
                entity = model.face_ids[int(native_index)]
            case _:
                continue
        number = int(external.split(" ", 1)[0].removeprefix("TShapes#"))
        declaration = decoded.shapes[number].tolerance
        if declaration is None:
            continue
        converted = declaration * factor
        if isfinite(converted):
            declared.append((entity, converted))
        else:
            unrepresentable[external] = unrepresentable_cad_tolerance_loss(
                f"{label} ({external})",
                declaration,
                f"{unit.symbol} ({unit.unit_id})",
                model.report.curve_surface_tolerance,
            )
    declarations = tuple(
        (shape.label, shape.tolerance)
        for shape in decoded.shapes.values()
        if shape.tolerance is not None
    )
    for external, value in declarations:
        converted = value * factor
        if isfinite(converted):
            converted_bounds.append(converted)
        elif external not in unrepresentable:
            unrepresentable[external] = unrepresentable_cad_tolerance_loss(
                external,
                value,
                f"{unit.symbol} ({unit.unit_id})",
                model.report.curve_surface_tolerance,
            )
    verified_gaps = (
        model.geometry.edge_face_gap_bounds
        if model.geometry.edge_face_gap_bounds is not None
        else (0.0,) * len(model.geometry.coedge_edges)
    )
    return _SourceTolerances(
        max(converted_bounds, default=None),
        build_cad_import_tolerance_evidence(
            model,
            declared,
            unrepresentable_losses=tuple(
                unrepresentable[external] for external in sorted(unrepresentable)
            ),
            verified_face_gaps=verified_gaps,
        ),
        declarations,
        len(unrepresentable),
    )


def _resolve_brep_text_healing_policy(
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
    unit: UnitDefinition,
    /,
    *,
    source_format: str = _FORMAT,
    source_digest: str | None = None,
    source_id: str | None = None,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    active_healing = _resolve_brep_text_healing_policy(policy, healing_policy)
    unit_meters = Fraction(unit.scale_to_reference)
    factor = length_factor(unit_meters, policy.coordinate_contract)
    decoded = _decode(resource.data, factor)
    resolver = _Resolver(decoded, policy, factor, healing_policy=active_healing)
    resolver.prestage_vertices_and_edges()
    resolver.stage_solid_definitions()
    resolver.walk(decoded.root, RigidPlacement.identity(), ())
    resolver.assembly_graph()
    digest = resource.digest if source_digest is None else source_digest
    identity = (
        resource.source_identity("brep-text", digest) if source_id is None else source_id
    )
    healing_evidence: BRepHealingEvidence | None = None
    healing_losses: tuple[AdapterLoss, ...] = ()
    if active_healing is not None:
        model, healing_evidence, healing_losses = heal_cad_stage(
            resolver.stage,
            active_healing,
            coordinate_contract=policy.coordinate_contract,
            source_id=identity,
            source_format=source_format,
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
            source_format=source_format,
            source_digest=digest,
            import_policy_id=policy.policy_id,
            tessellation=policy.tessellation,
        )
    geometry = model.geometry
    if geometry is None:
        raise RuntimeError("CadStage.publish.geometry must be present; got None")
    dropped = {name: count for name, count in decoded.derived.items() if count}
    losses = [
        AdapterLoss(
            name,
            "import",
            "dropped",
            f"{count} derived {name} records ignored; native tessellation is re-derived.",
            changes_interpretation=False,
        )
        for name, count in sorted(dropped.items())
    ]
    tolerances = _source_tolerances(
        decoded, model, resolver.stage.provenance, factor, unit
    )
    losses.extend(tolerances.evidence.losses)
    losses.extend(healing_losses)
    losses.extend(cad_import_stage_losses(resolver.stage))
    waivers = tuple(
        AdapterWaiver(
            loss,
            f"Explicit BRep text import under BRepHealingPolicy {active_healing.policy_id} "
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
        source_profile=_profile(decoded.version),
        coordinate_mapping=(
            f"source length unit {unit.symbol} -> "
            f"{policy.coordinate_contract.length_unit.symbol} (factor {factor!r})",
        ),
        preserved_fields=(
            "exact-carriers",
            "oriented-topology",
            "p-curves",
            "occurrence-placements",
            "assembly-membership",
        ),
        losses=losses,
        waivers=waivers,
    )
    counts = {
        "Curve2ds": len(decoded.curves2d),
        "Curves": len(decoded.curves),
        "Surfaces": len(decoded.surfaces),
    }
    for shape in decoded.shapes.values():
        counts[shape.kind] = counts.get(shape.kind, 0) + 1
    return CadImportResult(
        entity_metadata=None,
        source_tolerance=tolerances.maximum,
        source_tolerances=tolerances.declarations,
        tolerance_evidence=tolerances.evidence,
        model=model,
        format=_FORMAT,
        schema=f"cascade-topology-{decoded.version}",
        source_digest=digest,
        source_length_unit_meters=float(unit_meters),
        source_angle_unit_radians=1.0,
        report=report,
        coverage=resolver.stage.coverage(counts),
        provenance=(
            tuple(
                (label, external)
                for label, external in resolver.stage.provenance
                if external.startswith("TShapes#")
                and external.split(" ", 2)[1]
                == _NATIVE_TSHAPE_KINDS.get(label.split(":", 1)[0])
            )
            + tuple(sorted(resolver.assembly_provenance.items()))
            + (
                (
                    "root",
                    f"{decoded.root.orientation}{decoded.root.number} {decoded.root.location}",
                ),
            )
        )
        + (
            ()
            if resource.source_path is None
            else (("source-path", resource.source_path),)
        ),
        healing_evidence=healing_evidence,
    )


@checked
def decode_brep_text_resource(
    resource: CadResource,
    policy: CadImportPolicy,
    /,
    *,
    source_length_unit: UnitDefinition,
    source_format: str = _FORMAT,
    source_digest: str | None = None,
    source_id: str | None = None,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one mapped or caller-owned BRep text resource."""
    try:
        return _import(
            resource,
            policy,
            source_length_unit,
            source_format=source_format,
            source_digest=source_digest,
            source_id=source_id,
            healing_policy=healing_policy,
        )
    except CadInterchangeError:
        raise
    except (
        ValueError,
        TypeError,
        OverflowError,
        IndexError,
        KeyError,
        RecursionError,
    ) as error:
        malformed = refuse("malformed", "resource", str(error))
        raise malformed from error


@checked
def decode_brep_text_bytes(
    data: bytes,
    policy: CadImportPolicy,
    /,
    *,
    source_length_unit: UnitDefinition,
    source_path: str | None = None,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode caller-owned BRep text bytes."""
    return decode_cad_bytes(
        data,
        policy,
        decoder=partial(
            decode_brep_text_resource,
            source_length_unit=source_length_unit,
            healing_policy=healing_policy,
        ),
        source_path=source_path,
    )


@checked
def read_brep_text(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
    source_length_unit: UnitDefinition,
    healing_policy: BRepHealingPolicy | None = None,
) -> CadImportResult:
    """Decode one descriptor-owned local BRep text file."""
    return read_cad_file(
        path,
        policy,
        decoder=partial(
            decode_brep_text_resource,
            source_length_unit=source_length_unit,
            healing_policy=healing_policy,
        ),
        trusted_root=trusted_root,
    )
